"""End to end: build the tiny corpus with the real CLI, then query it.

The CLI runs in a subprocess (it keeps module-level state, installs signal
handlers and creates a writer guard), with fake embedders patched in by
run_litkit_fake.py, so no model, GPU or network is needed.
"""

import json
import os
import shutil
import sqlite3
import subprocess
import sys
from pathlib import Path

import faiss
import pytest

from conftest import CORPUS, downgrade_to_0_3_33, jats, pubmed_xml, write_tar
from litkit.index import faiss_load, kind_and_core

RUNNER = Path(__file__).with_name("run_litkit_fake.py")
FLAT = ["--chunks-index", "flat", "--papers-index", "flat"]


def litkit(workspace, *args):
    env = dict(os.environ, LITKIT_WORKSPACE=str(workspace))
    return subprocess.run(
        [sys.executable, str(RUNNER), *args],
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )


class CliFailed(Exception):
    """The CLI exited nonzero.

    Deliberately not an AssertionError: the known-bug tests are
    xfail(raises=AssertionError), so a crash in the code they exercise must
    fail them instead of counting as the expected failure.
    """


def _ok(proc):
    if proc.returncode != 0:
        raise CliFailed(f"exit {proc.returncode}\n{proc.stderr[-2000:]}")
    return proc


def _db(workspace):
    return sqlite3.connect(workspace / "sqlite" / "litkit.sqlite3")


def _count(workspace, sql):
    with _db(workspace) as conn:
        return conn.execute(sql).fetchone()[0]


def _ntotal(workspace, name):
    return faiss.read_index(str(workspace / "indices" / name)).ntotal


def _context_titles(stdout):
    """Titles of the '[i] Title (PMCID:...)' block headers in --no-llm output."""
    return [
        line.split("] ", 1)[1].split(" (PMCID")[0]
        for line in stdout.splitlines()
        if line[:1] == "[" and "] " in line and "(PMC" in line
    ]


# Chunks per article: one title+abstract chunk (ord -1) plus the packed body.
# Each CORPUS paragraph is ~140 chars, so up to 8 fit one 1200-char chunk:
# hiv 6 paragraphs -> 1 body chunk, egfr 4 -> 1, malaria 2 -> 1.
EXPECTED_PAPERS = 3
EXPECTED_CHUNKS = 3 * 2


@pytest.fixture
def corpus_dir(tmp_path):
    d = tmp_path / "tars"
    d.mkdir()
    write_tar(d / "a.tar", {f"{k}/{v['pmcid']}.nxml": jats(**v) for k, v in CORPUS.items()})
    return d


@pytest.fixture
def built(isolated_env, corpus_dir):
    proc = _ok(
        litkit(
            isolated_env,
            "--build-only",
            "--faiss-writer",
            "--rebuild",
            "--tar-dir",
            str(corpus_dir),
            *FLAT,
        )
    )
    return isolated_env, proc


class WrongResult(Exception):
    """A result that is wrong in a way other than the bug an xfail test is about.

    Raised instead of failing an assert, so it fails the xfail test instead of
    counting as the expected failure.
    """


def _check(ok, message):
    if not ok:
        raise WrongResult(message)


@pytest.mark.parametrize("paper_index", ["flat", "hnsw"])
def test_build_and_query_with_each_paper_index(isolated_env, corpus_dir, paper_index):
    """Control for the xfails below: HNSW is the default paper index."""
    ws = isolated_env / "library with spaces"
    args = ["--build-only", "--faiss-writer", "--rebuild", "--tar-dir", str(corpus_dir)]
    _ok(litkit(ws, *args, "--chunks-index", "flat", "--papers-index", paper_index))
    assert _ntotal(ws, "papers.faiss") == EXPECTED_PAPERS
    assert _ntotal(ws, "chunks.faiss") == EXPECTED_CHUNKS
    from litkit.index.introspection import kind_and_core

    assert kind_and_core(faiss.read_index(str(ws / "indices" / "papers.faiss")))[0] == paper_index
    question, title = QUESTIONS[1]
    proc = _ok(litkit(ws, "--no-llm", "--top-papers", "1", "--per-paper-cap", "0", question))
    assert set(_context_titles(proc.stdout)) == {title}
    assert CORPUS["egfr"]["paragraphs"][0] in proc.stdout


def test_build_counts_match_between_db_and_indexes(built):
    ws, proc = built
    assert _count(ws, "SELECT COUNT(*) FROM papers") == EXPECTED_PAPERS
    assert _count(ws, "SELECT COUNT(*) FROM chunks") == EXPECTED_CHUNKS
    assert _count(ws, "SELECT COUNT(*) FROM papers WHERE in_index=0") == 0
    assert _count(ws, "SELECT COUNT(*) FROM chunks WHERE in_index=0") == 0
    assert _ntotal(ws, "papers.faiss") == EXPECTED_PAPERS
    assert _ntotal(ws, "chunks.faiss") == EXPECTED_CHUNKS
    assert f"indexed {EXPECTED_PAPERS} papers and {EXPECTED_CHUNKS} chunks" in proc.stderr
    with _db(ws) as conn:
        rows = conn.execute("SELECT pmcid, pmid, title FROM papers ORDER BY pmcid").fetchall()
    assert rows == [(v["pmcid"], v["pmid"], v["title"]) for v in CORPUS.values()]


def test_short_jats_paragraphs_reach_the_body_index(isolated_env, tmp_path):
    from litkit.index.introspection import faiss_present_ids

    ws = isolated_env
    tars = tmp_path / "tars"
    tars.mkdir()
    articles = {
        "Alignment notes": ["Level the base."],
        "Bench notes": [
            "Close the inlet valve.",
            "Record the pressure reading in the log before proceeding.",
        ],
    }
    members = {
        f"{title}.xml": jats(title=title, abstract="Maintenance checklist.", paragraphs=paragraphs)
        for title, paragraphs in articles.items()
    }
    write_tar(tars / "notes.tar", members)
    _ok(litkit(ws, "--build-only", "--faiss-writer", "--tar-dir", str(tars), *FLAT))

    with _db(ws) as conn:
        rows = conn.execute(
            "SELECT p.title, c.text, c.id FROM chunks c JOIN papers p ON p.id = c.paper_id "
            "WHERE c.ord >= 0 ORDER BY p.title, c.ord"
        ).fetchall()
    assert [(title, text) for title, text, _ in rows] == [
        (title, " ".join(articles[title])) for title in sorted(articles)
    ]
    indexed = faiss_present_ids(faiss.read_index(str(ws / "indices" / "chunks.faiss")))
    assert indexed is not None
    assert {chunk_id for _, _, chunk_id in rows} <= indexed


@pytest.mark.parametrize("extension", [".tar", ".tar.gz"])
def test_imported_sources_survive_indexing(isolated_env, tmp_path, extension):
    from litkit.retrieval import get_chunks

    tars = tmp_path / "tars"
    tars.mkdir()
    pdf = """<article xmlns="urn:jats"><front><article-meta>
      <article-id pub-id-type="publisher-id">north/field.PDF</article-id>
      <title-group><article-title>Field manual</article-title></title-group>
      <abstract><p>Setup instructions.</p></abstract></article-meta></front>
      <body><sec sec-type="page"><label>1</label><p>Clean the rim.</p></sec>
      <sec sec-type="page"><label>2</label></sec>
      <sec sec-type="page"><label>3</label><sec><p>Level the base.</p></sec></sec>
      </body></article>"""
    note = """<article><front><article-meta>
      <article-id pub-id-type="publisher-id" specific-use="corpus-source">south/note.md</article-id>
      <title-group><article-title>Logbook</article-title></title-group>
      </article-meta></front><body><p>Record the time.</p></body></article>"""
    write_tar(
        tars / ("inputs" + extension),
        {
            "north/field.PDF.xml": pdf,
            "renamed.xml": note,
            "journal.xml": note.replace(' specific-use="corpus-source"', ""),
        },
    )
    _ok(litkit(isolated_env, "--build-only", "--faiss-writer", "--tar-dir", str(tars), *FLAT))
    with _db(isolated_env) as conn:
        ids = [row[0] for row in conn.execute("SELECT id FROM chunks ORDER BY id DESC")]
        rows = get_chunks(conn, ids)
    assert [r["id"] for r in rows] == ids
    assert {(r["text"], r["page"]) for r in rows if r["source_path"] == "north/field.PDF"} == {
        ("Field manual Setup instructions.", None),
        ("Clean the rim.", 1),
        ("Level the base.", 3),
    }
    assert {(r["source_path"], r["page"]) for r in rows if r["text"] == "Record the time."} == {
        ("south/note.md", None),
        (None, None),
    }


def test_reconcile_only_can_run_without_explicit_writer_flag(built):
    ws, _ = built
    _ok(litkit(ws, "--reconcile-only"))
    question, title = QUESTIONS[1]
    proc = _ok(litkit(ws, "--no-llm", "--top-papers", "1", "--per-paper-cap", "0", question))
    assert set(_context_titles(proc.stdout)) == {title}
    assert CORPUS["egfr"]["paragraphs"][0] in proc.stdout


def test_index_ids_are_database_ids(built):
    ws, _ = built
    from litkit.index.introspection import faiss_present_ids

    with _db(ws) as conn:
        paper_ids = {r[0] for r in conn.execute("SELECT id FROM papers")}
        chunk_ids = {r[0] for r in conn.execute("SELECT id FROM chunks")}
    assert faiss_present_ids(faiss.read_index(str(ws / "indices" / "papers.faiss"))) == paper_ids
    assert faiss_present_ids(faiss.read_index(str(ws / "indices" / "chunks.faiss"))) == chunk_ids


# Stage 1 ranks papers by title + abstract, so each question shares several words
# with its paper's title and abstract. test_questions_rank_their_paper_first_for_any_hash
# checks that this doesn't depend on how the fake embedder's hashes happen to fall.
QUESTIONS = [
    ("Does HIV entry require CD4 and CCR5?", CORPUS["hiv"]["title"]),
    ("EGFR signaling drives carcinoma proliferation", CORPUS["egfr"]["title"]),
    ("Plasmodium sporozoites invade the liver", CORPUS["malaria"]["title"]),
]


@pytest.mark.parametrize(("question", "title"), QUESTIONS)
def test_questions_rank_their_paper_first_for_any_hash(question, title):
    """Oracle check for the query tests: re-salt the token hashes (equivalent to any
    other choice of words) and count how often Stage 1 would rank the right paper first."""
    import hashlib

    import numpy as np

    from conftest import FakeEmbedder

    papers = [v["title"] + " " + v["abstract"] for v in CORPUS.values()]
    right = [v["title"] for v in CORPUS.values()].index(title)

    class Salted(FakeEmbedder):
        def __init__(self, dim, salt):
            super().__init__(dim)
            self.salt = salt

        def _token_vec(self, tok):
            h = hashlib.sha256(f"{self.salt}:{tok}".encode()).digest()[:8]
            v = np.random.default_rng(int.from_bytes(h, "little")).standard_normal(self.dim)
            return v / np.linalg.norm(v)

    wins = 0
    for salt in range(200):
        emb = Salted(32, salt)
        wins += int(np.argmax(emb.encode(papers) @ emb.encode([question])[0]) == right)
    # Measured over 1000 salts: >= 99.7% for each question at dim 32 (the wording
    # this replaced won 50.7%). 95% over 200 salts still fails a question that
    # shares no title/abstract words with its paper (~33%).
    assert wins >= 190


@pytest.mark.parametrize(("question", "title"), QUESTIONS)
def test_query_retrieves_the_matching_paper(built, question, title):
    ws, _ = built
    proc = _ok(litkit(ws, "--no-llm", "--top-papers", "1", "--per-paper-cap", "0", question))
    assert set(_context_titles(proc.stdout)) == {title}


@pytest.mark.parametrize(("cap", "hiv_chunks"), [("3", 3), ("2", 2), ("0", 4)])
def test_per_paper_cap_limits_chunks_per_paper(isolated_env, corpus_dir, cap, hiv_chunks):
    """Every paper is shortlisted. With 300-character chunks, 2 of
    the ~140-character paragraphs fit per chunk: HIV has 6 paragraphs -> 3 body
    chunks + title/abstract = 4, EGFR 4 -> 2 + 1 = 3, malaria 2 -> 1 + 1 = 2.
    So a cap of 3 or 2 binds for HIV, and 0 means no cap."""
    ws = isolated_env
    small = ["--chunk-target-chars", "300", "--chunk-min-chars", "0"]
    args = ["--build-only", "--faiss-writer", "--rebuild", "--tar-dir", str(corpus_dir)]
    _ok(litkit(ws, *args, *FLAT, *small))
    with _db(ws) as conn:
        per_paper = dict(
            conn.execute(
                "SELECT p.pmcid, COUNT(*) FROM chunks c JOIN papers p ON p.id = c.paper_id"
                " GROUP BY p.id"
            ).fetchall()
        )
    assert per_paper == {"PMC100001": 4, "PMC100002": 3, "PMC100003": 2}
    question, title = QUESTIONS[0]
    proc = _ok(litkit(ws, "--no-llm", "--top-papers", "3", "--per-paper-cap", cap, question))
    titles = _context_titles(proc.stdout)
    assert titles[0] == title
    assert titles.count(title) == hiv_chunks


def test_query_with_default_cap_stays_in_shortlist(built):
    ws, _ = built
    question, title = QUESTIONS[0]
    proc = _ok(litkit(ws, "--no-llm", "--top-papers", "1", question))
    titles = _context_titles(proc.stdout)
    assert set(titles) == {title}


@pytest.mark.parametrize("setting", ["flag", "environment"])
def test_cli_can_explicitly_frontload_lexical_hits_outside_shortlist(built, monkeypatch, setting):
    ws, _ = built
    question, title = QUESTIONS[0]
    args = ["--no-llm", "--top-papers", "1"]
    if setting == "flag":
        args.append("--allow-global-lexical")
    else:
        monkeypatch.setenv("LITKIT_ALLOW_GLOBAL_LEXICAL", "1")
    proc = _ok(litkit(ws, *args, f"{question} EGFR"))
    assert "global Stage-2 fallback" not in proc.stderr
    assert set(_context_titles(proc.stdout)) == {title, CORPUS["egfr"]["title"]}


def _chunk_rows(ws):
    with _db(ws) as conn:
        return conn.execute("SELECT id, paper_id, ord, text FROM chunks ORDER BY id").fetchall()


def test_update_skips_seen_members(built, corpus_dir):
    ws, _ = built
    before = _chunk_rows(ws)
    proc = _ok(
        litkit(
            ws, "--build-only", "--faiss-writer", "--update", "--tar-dir", str(corpus_dir), *FLAT
        )
    )
    assert "indexed 0 papers and 0 chunks" in proc.stderr
    # Unchanged members are skipped, not deleted and re-inserted under new ids.
    assert _chunk_rows(ws) == before
    assert _ntotal(ws, "chunks.faiss") == EXPECTED_CHUNKS


def test_update_without_checkpoint_skips_via_files_table(built, corpus_dir):
    """The checkpoint normally skips a finished tar; without it, the files table must."""
    ws, _ = built
    before = _chunk_rows(ws)
    (ws / "sqlite" / "build_checkpoint.json").unlink()
    proc = _ok(
        litkit(
            ws, "--build-only", "--faiss-writer", "--update", "--tar-dir", str(corpus_dir), *FLAT
        )
    )
    assert "resume=#0" in proc.stderr
    assert "indexed 0 papers and 0 chunks" in proc.stderr
    assert _chunk_rows(ws) == before


def test_update_adds_new_tar(built, corpus_dir):
    ws, _ = built
    extra = dict(
        pmcid="PMC100009",
        pmid="900009",
        title="Prion folding",
        abstract="Prions misfold.",
        paragraphs=[],
    )
    write_tar(corpus_dir / "b.tar", {"x/PMC100009.nxml": jats(**extra)})
    _ok(
        litkit(
            ws, "--build-only", "--faiss-writer", "--update", "--tar-dir", str(corpus_dir), *FLAT
        )
    )
    assert _count(ws, "SELECT COUNT(*) FROM papers") == EXPECTED_PAPERS + 1
    # No body paragraphs: the build packs the abstract as the body (ingest_loop.py,
    # `paras = meta["paragraphs"] or [ab]`), so 2 chunks: title+abstract and abstract.
    assert _count(ws, "SELECT COUNT(*) FROM chunks") == EXPECTED_CHUNKS + 2
    assert _ntotal(ws, "papers.faiss") == EXPECTED_PAPERS + 1
    assert _ntotal(ws, "chunks.faiss") == EXPECTED_CHUNKS + 2


def test_update_upgrades_workspace_created_before_doc_id(built, corpus_dir):
    """#10: a workspace built before 0.3.34 failed every build with "no such column:
    doc_id". After the upgrade, --update adds only the new paper, and queries work."""
    ws, _ = built
    downgrade_to_0_3_33(ws)
    extra = dict(
        pmcid="PMC100009",
        pmid="900009",
        title="Prion folding",
        abstract="Prions misfold.",
        paragraphs=[],
    )
    write_tar(corpus_dir / "b.tar", {"x/PMC100009.nxml": jats(**extra)})
    _ok(
        litkit(
            ws, "--build-only", "--faiss-writer", "--update", "--tar-dir", str(corpus_dir), *FLAT
        )
    )
    # The old papers are neither re-embedded nor re-chunked: one paper and 2 chunks more.
    assert _count(ws, "SELECT COUNT(*) FROM papers") == EXPECTED_PAPERS + 1
    assert _count(ws, "SELECT COUNT(*) FROM chunks") == EXPECTED_CHUNKS + 2
    assert _ntotal(ws, "papers.faiss") == EXPECTED_PAPERS + 1
    assert _ntotal(ws, "chunks.faiss") == EXPECTED_CHUNKS + 2
    assert _count(ws, "SELECT COUNT(*) FROM papers WHERE in_index = 0") == 0
    title = CORPUS["hiv"]["title"]
    proc = _ok(litkit(ws, "--no-llm", "--top-papers", "1", "--per-paper-cap", "0", title))
    assert set(_context_titles(proc.stdout)) == {title}


# The paper index type matters for #7: HNSW, the default, can't remove vectors.
PAPER_INDEXES = ["flat", "hnsw"]


def test_update_refreshes_metadata_of_a_revised_member(isolated_env, tmp_path):
    """A member revised in place replaces the paper's title and metadata, not only its chunks."""
    ws = isolated_env
    tars = tmp_path / "tars"
    tars.mkdir()

    def article(title, doi, year, paragraph):
        xml = jats(pmcid="PMC900001", title=title, abstract="Kinase assay.", paragraphs=[paragraph])
        meta = f'<article-id pub-id-type="doi">{doi}</article-id>'
        date = f'<pub-date pub-type="ppub"><year>{year}</year></pub-date>'
        return xml.replace("<title-group>", meta + "<title-group>").replace(
            "</title-group>", "</title-group>" + date
        )

    write_tar(
        tars / "a.tar", {"a/PMC900001.nxml": article("Old title", "10.1/old", 2001, "First.")}
    )
    _ok(litkit(ws, "--build-only", "--faiss-writer", "--tar-dir", str(tars), *FLAT))
    write_tar(
        tars / "a.tar",
        {"a/PMC900001.nxml": article("Revised title", "10.1/new", 2002, "Second version.")},
    )
    (ws / "sqlite" / "build_checkpoint.json").unlink()
    _ok(litkit(ws, "--build-only", "--faiss-writer", "--update", "--tar-dir", str(tars), *FLAT))

    with _db(ws) as conn:
        papers = conn.execute("SELECT title, doi, year FROM papers").fetchall()
        body = conn.execute("SELECT text FROM chunks WHERE ord >= 0").fetchall()
    assert papers == [("Revised title", "10.1/new", 2002)]
    assert body == [("Second version.",)]


def test_update_of_revised_member_consolidates_a_previously_separate_pmid(isolated_env, tmp_path):
    """A revision links the formerly PMID-only PubMed and PMCID-only records."""
    ws = isolated_env
    tars = tmp_path / "tars"
    tars.mkdir()
    pubmed = pubmed_xml("900005", "PubMed record", "Abstract of the PubMed record.")

    def tar(pmid, body):
        article = jats(pmcid="PMC777777", pmid=pmid, title="PMC article", paragraphs=[body])
        write_tar(tars / "a.tar", {"edge/pubmed.xml": pubmed, "x/PMC777777.nxml": article})

    tar("", "ORIGINAL body.")
    _ok(litkit(ws, "--build-only", "--faiss-writer", "--tar-dir", str(tars), *FLAT))
    tar("900005", "REVISED body text.")
    (ws / "sqlite" / "build_checkpoint.json").unlink()
    _ok(litkit(ws, "--build-only", "--faiss-writer", "--update", "--tar-dir", str(tars), *FLAT))

    with _db(ws) as conn:
        papers = conn.execute("SELECT title, pmid, pmcid FROM papers ORDER BY title").fetchall()
        body = conn.execute(
            "SELECT c.text FROM chunks c JOIN papers p ON p.id = c.paper_id "
            "WHERE p.pmcid = 'PMC777777' AND c.ord >= 0"
        ).fetchall()
    assert papers == [("PMC article", "900005", "PMC777777")]
    assert body == [("REVISED body text.",)]


def _index_args(paper_index):
    return ["--chunks-index", "flat", "--papers-index", paper_index]


@pytest.mark.parametrize("paper_index", PAPER_INDEXES)
def test_update_same_pmcid_in_new_tar_does_not_duplicate(isolated_env, corpus_dir, paper_index):
    ws = isolated_env
    build = ["--build-only", "--faiss-writer", "--tar-dir", str(corpus_dir)]
    _ok(litkit(ws, *build, "--rebuild", *_index_args(paper_index)))
    write_tar(corpus_dir / "b.tar", {"dup/PMC100001.nxml": jats(**CORPUS["hiv"])})
    _ok(litkit(ws, *build, "--update", *_index_args(paper_index)))
    _check_nothing_lost(ws)
    assert _count(ws, "SELECT COUNT(*) FROM chunks") == EXPECTED_CHUNKS
    _assert_db_matches_indexes(ws)


def _check_nothing_lost(ws):
    """Each CORPUS paper still has its 2 chunks and every row has a vector; losing
    them is a different bug from #7's duplicates, so it must not satisfy the xfail."""
    with _db(ws) as conn:
        n_chunks = dict(
            conn.execute(
                "SELECT p.pmcid, COUNT(c.id) FROM papers p"
                " LEFT JOIN chunks c ON c.paper_id = p.id GROUP BY p.id"
            ).fetchall()
        )
    short = {v["pmcid"]: n_chunks.get(v["pmcid"], 0) for v in CORPUS.values()}
    _check(all(n >= 2 for n in short.values()), f"a paper lost its chunks: {short}")
    _check(
        _ntotal(ws, "papers.faiss") >= _count(ws, "SELECT COUNT(*) FROM papers"),
        "paper vectors lost",
    )
    _check(
        _ntotal(ws, "chunks.faiss") >= _count(ws, "SELECT COUNT(*) FROM chunks"),
        "chunk vectors lost",
    )


def _assert_db_matches_indexes(ws):
    assert _ntotal(ws, "papers.faiss") == _count(ws, "SELECT COUNT(*) FROM papers")
    assert _ntotal(ws, "chunks.faiss") == _count(ws, "SELECT COUNT(*) FROM chunks")


@pytest.mark.parametrize(
    "batch",
    [
        # Batches of 1 flush the first copy before the second arrives: on main this
        # leaves a second paper vector (skip_dedup during --rebuild).
        "1",
        # The default batch still holds the first copy's chunks when the second
        # arrives, so a fix that only removes indexed vectors leaves orphans.
        "20000",
    ],
)
@pytest.mark.parametrize("paper_index", PAPER_INDEXES)
def test_rebuild_same_pmcid_in_two_tars_keeps_one_copy(
    isolated_env, tiny_corpus, batch, paper_index
):
    args = ["--build-only", "--faiss-writer", "--rebuild", "--tar-dir", str(tiny_corpus)]
    args += _index_args(paper_index)
    _ok(litkit(isolated_env, *args, "--paper-batch", batch, "--chunk-batch", batch))
    _check_nothing_lost(isolated_env)
    _assert_db_matches_indexes(isolated_env)
    with _db(isolated_env) as conn:
        (n,) = conn.execute(
            "SELECT COUNT(*) FROM chunks c JOIN papers p ON p.id = c.paper_id"
            " WHERE p.pmcid = 'PMC100001'"
        ).fetchone()
    assert n == 2  # title+abstract chunk and one body chunk, once


def test_compressed_tar_builds_the_same_as_uncompressed(isolated_env, tmp_path, built):
    """.tar.gz goes through the sequential parser; .tar through the parallel one."""
    ws_tar, _ = built
    gz = tmp_path / "gz"
    gz.mkdir()
    write_tar(gz / "a.tar.gz", {f"{k}/{v['pmcid']}.nxml": jats(**v) for k, v in CORPUS.items()})
    ws_gz = tmp_path / "ws_gz"
    _ok(litkit(ws_gz, "--build-only", "--faiss-writer", "--rebuild", "--tar-dir", str(gz), *FLAT))
    rows = "SELECT p.pmcid, c.ord, c.text FROM chunks c JOIN papers p ON p.id = c.paper_id ORDER BY 1, 2"
    with _db(ws_tar) as a, _db(ws_gz) as b:
        assert b.execute(rows).fetchall() == a.execute(rows).fetchall()
    _assert_db_matches_indexes(ws_gz)


def test_manifest_build_continues_past_rootless_xml(isolated_env, tmp_path):
    archive = write_tar(
        tmp_path / "baseline.2025-06-26.tar.gz",
        {
            "first.xml": jats(**CORPUS["egfr"]),
            "bad.nxml": "not an article",
            "last.xml": jats(**CORPUS["malaria"]),
        },
    )
    manifest = tmp_path / "corpus.manifest"
    manifest.write_text(f"absent.tar\n{archive.name.removesuffix('.tar.gz')}\n")
    build = ["--build-only", "--faiss-writer", "--tar-manifest", str(manifest), *FLAT]
    proc = _ok(litkit(isolated_env, "--rebuild", *build))
    assert "absent.tar" in proc.stderr
    with _db(isolated_env) as conn:
        pmcids = set(conn.execute("SELECT pmcid FROM papers"))
    assert pmcids == {(CORPUS["egfr"]["pmcid"],), (CORPUS["malaria"]["pmcid"],)}
    before = _chunk_rows(isolated_env)
    assert len(before) == 4
    _ok(litkit(isolated_env, "--update", *build))
    assert _chunk_rows(isolated_env) == before
    _assert_db_matches_indexes(isolated_env)


@pytest.mark.parametrize("bootstrap", [False, True], ids=["new", "reopen-untrained"])
def test_ivfpq_fallback_indexes_title_only_archive(isolated_env, tmp_path, monkeypatch, bootstrap):
    archive = write_tar(
        tmp_path / "titles.tar.gz", {"only.xml": jats(pmcid="PMC99", title="Title only")}
    )
    manifest = tmp_path / "corpus.manifest"
    manifest.write_text(archive.name)
    args = ["--build-only", "--faiss-writer", "--chunks-index", "ivfpq", "--ivf-nlist", "16"]
    if bootstrap:
        monkeypatch.setenv("FAKE_EMBED_DIM", "768")  # Dimensions of the bootstrapped indexes.
        _ok(litkit(isolated_env, "--init-indices-only", *args))
        (isolated_env / "indices" / "chunks.trained.json").write_text("stale")
    mode = "--update" if bootstrap else "--rebuild"
    proc = _ok(litkit(isolated_env, mode, *args, "--tar-manifest", str(manifest)))
    assert "no chunk texts found for training" in proc.stderr
    index = faiss_load(isolated_env / "indices" / "chunks.faiss")
    assert kind_and_core(index)[0] == "flat"
    assert index.ntotal == 1
    assert _count(isolated_env, "SELECT COUNT(*) FROM chunks WHERE in_index=1") == 1
    assert not (isolated_env / "indices" / "chunks.trained.json").exists()


def test_edge_case_members_are_skipped(isolated_env, tiny_corpus):
    """Empty <article>, no abstract, PubMed record and a non-XML member, in a .tar."""
    tar_dir = tiny_corpus.parent / "only_a"
    tar_dir.mkdir()
    (tiny_corpus / "corpus_a.tar").rename(tar_dir / "corpus_a.tar")
    _ok(
        litkit(
            isolated_env,
            "--build-only",
            "--faiss-writer",
            "--rebuild",
            "--tar-dir",
            str(tar_dir),
            *FLAT,
        )
    )
    with _db(isolated_env) as conn:
        titles = {r[0] for r in conn.execute("SELECT title FROM papers")}
    # The empty article yields no paper; the other five are ingested.
    assert titles == {v["title"] for v in CORPUS.values()} | {"No abstract here", "A PubMed record"}


def test_rebuild_without_yes_refuses_noninteractively(isolated_env, corpus_dir):
    env = dict(os.environ, LITKIT_WORKSPACE=str(isolated_env))
    env.pop("LITKIT_ASSUME_YES")
    proc = subprocess.run(
        [
            sys.executable,
            str(RUNNER),
            "--build-only",
            "--faiss-writer",
            "--rebuild",
            "--tar-dir",
            str(corpus_dir),
            *FLAT,
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
        stdin=subprocess.DEVNULL,
    )
    assert proc.returncode == 2
    assert "Refusing to proceed non-interactively" in proc.stderr


def test_writer_consume_segments_reports_partial_pass_and_retries_in_order(
    isolated_env, corpus_dir
):
    import numpy as np

    from litkit.segments import SegmentWriter
    from litkit.segments.ingest import _glob_segment_files

    ws = isolated_env
    args = ["--build-only", "--faiss-writer", "--tar-dir", str(corpus_dir), *FLAT]
    _ok(litkit(ws, *args, "--rebuild"))
    with _db(ws) as db:
        pid, doc = db.execute("SELECT id, doc_id FROM papers ORDER BY id LIMIT 1").fetchone()
    path = ws / "indices" / "papers.faiss"
    vectors = np.eye(3, faiss_load(path).d, dtype=np.float32)
    segments = ws / "emb_segments"
    writer = SegmentWriter(segments, dtype="fp32")
    for vector in vectors:
        writer.write(doc_ids=[doc], vecs=vector.reshape(1, -1))
    writer.finalize()
    first, damaged, last = _glob_segment_files(segments, "papers")
    payload = damaged.read_bytes()
    damaged.write_bytes(b"incomplete")
    failed = litkit(ws, *args, "--consume-segments")
    assert failed.returncode != 0
    assert "Segment ingestion stopped before completion" in failed.stderr
    assert damaged.name in failed.stderr
    assert not first.exists() and last.exists()
    np.testing.assert_array_equal(faiss_load(path).reconstruct(pid), vectors[0])
    damaged.write_bytes(payload)
    _ok(litkit(ws, *args, "--consume-segments"))
    np.testing.assert_array_equal(faiss_load(path).reconstruct(pid), vectors[2])


@pytest.mark.parametrize("interruption", ["copy", "ready", "publish"])
def test_local_shard_transfer_survives_interruption(
    isolated_env, corpus_dir, monkeypatch, interruption
):
    from litkit.db import handoff
    from litkit.segments import discovery

    shared = isolated_env
    local = shared.parent / "node-local"
    monkeypatch.setenv("FAKE_EMBED_DIM", "768")
    _ok(litkit(shared, "--init-indices-only", "--faiss-writer", *FLAT))
    produce = ["--build-only", "--embed-producer", "--tar-dir", str(corpus_dir)]
    consume = ["--build-only", "--consume-only", "--faiss-writer"]
    _ok(litkit(local, *produce))

    copy = handoff._copy_file
    rename = Path.replace
    with monkeypatch.context() as fault:

        def fail_copy(path, dest):
            if path.suffix == ".npz":
                raise OSError("transfer interrupted")
            return copy(path, dest)

        def fail_publish(path, dest):
            if interruption == "ready" and dest.name == "READY":
                rename(path, dest)
                raise OSError("transfer interrupted")
            if interruption == "publish" and path.suffix == ".done":
                raise OSError("transfer interrupted")
            return rename(path, dest)

        if interruption == "copy":
            fault.setattr(handoff, "_copy_file", fail_copy)
        else:
            fault.setattr(Path, "replace", fail_publish)
        with pytest.raises(OSError, match="transfer interrupted"):
            handoff.copy_handoff(local, shared, 0)

    assert not (shared / "emb_segments" / "producer_0.done").exists()
    if interruption == "ready":
        assert not list((shared / "emb_segments").glob("*.npz"))
        result = subprocess.check_output(
            [sys.executable, "-I", discovery.__file__, "resume", str(shared / "emb_segments")],
            text=True,
        )
        assert result.strip() == "1"
    if interruption == "copy":
        assert not (shared / "sqlite" / "litkit_shard_00.sqlite3").exists()
        assert not list((shared / "emb_segments").glob("*.npz"))
        _ok(litkit(shared, *produce))  # Supported fallback to direct shared storage
    _ok(litkit(shared, *consume))
    assert not list(shared.glob("*/.litkit-handoff-*"))
    with _db(shared) as db:
        for table in ("papers", "chunks"):
            rows = db.execute(f"SELECT id, in_index FROM {table} ORDER BY id").fetchall()
            assert rows and all(flag == 1 for _, flag in rows)
            index = faiss_load(shared / "indices" / f"{table}.faiss")
            assert sorted(faiss.vector_to_array(index.id_map)) == [pid for pid, _ in rows]
    if interruption == "publish":
        assert not (shared / "emb_segments" / "producer_0.done").exists()
        handoff.copy_handoff(
            local, shared, 0
        )  # Retrying the same transfer after consumption is harmless.
        assert not (shared / "emb_segments" / "producer_0.done").exists()
        assert not list((shared / "emb_segments").glob("*.npz"))
        fresh = shared.parent / "next-node"
        (fresh / "sqlite").mkdir(parents=True)
        (fresh / "emb_segments").mkdir()
        assert handoff.prepare_local_shard(fresh, shared, 0)
        monkeypatch.setenv("LITKIT_MERGED_DB", str(shared / "sqlite" / "litkit.sqlite3"))
        _ok(litkit(fresh, *produce))
        assert not list((fresh / "emb_segments").glob("*.npz"))
        handoff.copy_handoff(fresh, shared, 0)
        assert (shared / "emb_segments" / "producer_0.done").is_file()
        _ok(litkit(shared, *consume))
        assert not (shared / "emb_segments" / "producer_0.done").exists()


@pytest.mark.parametrize("node_local", [False, True])
@pytest.mark.parametrize("paper_index", ["flat", "hnsw"])
def test_detached_checkpoint_and_incremental_alias(
    isolated_env, tmp_path, monkeypatch, node_local, paper_index
):
    import numpy as np

    from conftest import FakeEmbedder
    from litkit.db import handoff

    shared = isolated_env
    tars = tmp_path / "archives"
    tars.mkdir()
    original = tars / "a.tar"
    write_tar(
        original,
        {
            "original.xml": jats(title="Original", pmcid="PMC42", paragraphs=["Original body."]),
            "control.xml": jats(title="Unchanged", pmcid="PMC43"),
        },
    )
    monkeypatch.setenv("FAKE_EMBED_DIM", "768")
    _ok(litkit(shared, "--init-indices-only", "--faiss-writer", *_index_args(paper_index)))
    # Older rsync jobs could install this checkpoint before installing the shard.
    checkpoint = shared / "sqlite" / "build_checkpoint_shard_00.json"
    checkpoint.write_text(json.dumps({"build_stream": {str(original): 1}}))
    monkeypatch.setenv("LITKIT_MERGED_DB", str(shared / "sqlite" / "litkit.sqlite3"))

    for run, title in enumerate(("Original", "Revision", "Title only")):
        if run == 1:
            revision = (
                jats(title="Revision", pmcid="PMC42", paragraphs=["New body."])
                .replace(
                    "<article-meta>",
                    '<article-meta><article-id pub-id-type="publisher-id" '
                    'specific-use="corpus-source">revised.pdf</article-id>',
                )
                .replace("<body><sec>", '<body><sec sec-type="page"><label>6</label>')
            )
            write_tar(tars / "b.tar", {"alias.xml": revision})
        if run == 2:
            write_tar(tars / "c.tar", {"short.xml": jats(title="Title only", pmcid="PMC42")})
        workspace = tmp_path / f"job-{run}" if node_local else shared
        if node_local:
            (workspace / "sqlite").mkdir(parents=True)
            (workspace / "emb_segments").mkdir()
            assert handoff.prepare_local_shard(workspace, shared, 0)
        _ok(litkit(workspace, "--build-only", "--embed-producer", "--tar-dir", str(tars)))
        if node_local:
            handoff.copy_handoff(workspace, shared, 0)
        _ok(litkit(shared, "--consume-only", "--faiss-writer"))
        with _db(shared) as db:
            assert db.execute(
                "SELECT doc_id FROM papers WHERE pmcid='PMC42' AND in_index=1"
            ).fetchall() == [(f"tar://{original}!/original.xml",)]
            assert db.execute("SELECT count(*) FROM files").fetchone() == (run + 2,)
            expected = [[title, "Original body."], [title, "New body."], [title]][run]
            assert db.execute(
                "SELECT title, source_path FROM papers WHERE pmcid='PMC42'"
            ).fetchone() == (title, "revised.pdf" if run == 1 else None)
            assert (
                db.execute(
                    "SELECT c.page FROM chunks c JOIN papers p ON p.id=c.paper_id "
                    "WHERE p.pmcid='PMC42' AND c.ord=0"
                ).fetchall()
                == [[(None,)], [(6,)], []][run]
            )
            paper = faiss_load(shared / "indices" / "papers.faiss")
            papers = db.execute(
                "SELECT id, COALESCE(embedding_text, title) FROM papers WHERE in_index=1 ORDER BY id"
            ).fetchall()
            assert sorted(faiss.vector_to_array(paper.id_map)) == [pid for pid, _ in papers]
            assert len(papers) == 2
            for pid, text in papers:
                np.testing.assert_allclose(
                    paper.reconstruct(pid), FakeEmbedder(768).encode([text])[0], atol=3e-4
                )
            rows = db.execute(
                "SELECT c.id, c.text, c.in_index FROM chunks c JOIN papers p ON p.id=c.paper_id "
                "ORDER BY p.pmcid, c.ord"
            ).fetchall()
            assert [text for _, text, flag in rows if flag] == [*expected, "Unchanged"]
            index = faiss_load(shared / "indices" / "chunks.faiss")
            assert sorted(faiss.vector_to_array(index.id_map)) == sorted(cid for cid, _, _ in rows)
            for cid, text, _ in rows:
                np.testing.assert_allclose(
                    index.reconstruct(cid), FakeEmbedder(768).encode([text])[0], atol=3e-4
                )
        assert not list((shared / "emb_segments").glob("*.unresolved.*"))


@pytest.mark.parametrize("paper_index,numeric", [("flat", False), ("hnsw", True)])
def test_reconcile_and_hashless_segments_preserve_revised_vectors(
    isolated_env, tmp_path, monkeypatch, paper_index, numeric
):
    from contextlib import closing

    import numpy as np

    from conftest import FakeEmbedder
    from litkit.db import merge_shard_databases
    from litkit.segments import ChunkSegmentWriter, SegmentWriter

    ws = isolated_env
    tars = tmp_path / "tars"
    tars.mkdir()
    monkeypatch.setenv("FAKE_EMBED_DIM", "768")
    _ok(litkit(ws, "--init-indices-only", "--faiss-writer", *_index_args(paper_index)))
    produce = ["--build-only", "--embed-producer", "--tar-dir", str(tars)]
    consume = ["--consume-only", "--faiss-writer"]
    write_tar(
        tars / "a.tar",
        {
            "a.xml": jats(pmcid="PMC1", title="Original", paragraphs=["Removed passage."]),
            "b.xml": jats(pmcid="PMC2", title="Control"),
        },
    )
    _ok(litkit(ws, *produce))
    _ok(litkit(ws, *consume))
    with closing(_db(ws)) as db:
        removed = db.execute("SELECT id FROM chunks WHERE ord=0").fetchone()[0]
    write_tar(tars / "b.tar", {"alias.xml": jats(pmcid="PMC1", title="Revision")})
    _ok(litkit(ws, *produce))
    segments = ws / "emb_segments"
    with closing(_db(ws)) as db:
        merge_shard_databases(db, segment_dir=segments)
        assert db.execute("SELECT in_index FROM papers WHERE pmcid='PMC1'").fetchone() == (0,)

    embedder = FakeEmbedder(768)
    for step in ("reconcile", "consume", "legacy"):
        if step == "reconcile":
            _ok(litkit(ws, "--reconcile-only"))
        else:
            _ok(litkit(ws, *consume))
        with closing(_db(ws)) as db:
            papers = db.execute(
                "SELECT id, doc_id, title, in_index FROM papers ORDER BY pmcid"
            ).fetchall()
            chunks = db.execute(
                "SELECT c.id, p.doc_id, c.text, c.in_index FROM chunks c JOIN papers p "
                "ON c.paper_id=p.id ORDER BY p.pmcid"
            ).fetchall()
        for table, rows in (("papers", papers), ("chunks", chunks)):
            assert [(text, indexed) for _, _, text, indexed in rows] == [
                ("Revision", 1),
                ("Control", 1),
            ]
            index = faiss_load(ws / "indices" / f"{table}.faiss")
            assert sorted(faiss.vector_to_array(index.id_map)) == sorted(i for i, _, _, _ in rows)
            for i, _, text, _ in rows:
                np.testing.assert_allclose(
                    index.reconstruct(i), embedder.encode([text])[0], atol=3e-4
                )
        if step == "consume":
            docs = [doc for _, doc, _, _ in papers]
            vectors = embedder.encode(["Original", "Control"])
            if numeric:
                np.savez(segments / "papers_old.npz", ids=[r[0] for r in papers], vecs=vectors)
                np.savez(
                    segments / "chunks_old.npz",
                    ids=[r[0] for r in chunks] + [removed],
                    emb=np.vstack([vectors, vectors[0]]),
                )
            else:
                pw = SegmentWriter(segments)
                pw.write(doc_ids=docs, vecs=vectors)
                pw.finalize()
                cw = ChunkSegmentWriter(segments)
                cw.write(paper_doc_ids=docs, ords=[-1, -1], vecs=vectors)
                cw.finalize()
            (segments / "producer_0.done").touch()  # The simulated legacy producer has finished.
    assert len(list(segments.glob("*.unverified.*"))) == 2


@pytest.mark.parametrize("newer_local", [True, False])
def test_retained_local_shard_cannot_replace_newer_progress(
    isolated_env, tmp_path, monkeypatch, newer_local
):
    from litkit.db import handoff
    from litkit.db.sharding import producer_shard_lock

    shared = isolated_env
    sql = shared / "sqlite"
    tars = tmp_path / "archives"
    tars.mkdir()
    write_tar(tars / "a.tar", {"a.xml": jats(title="A")})
    produce = ["--build-only", "--embed-producer", "--tar-dir", str(tars)]
    monkeypatch.setenv("FAKE_EMBED_DIM", "768")
    monkeypatch.setenv("LITKIT_MERGED_DB", str(sql / "litkit.sqlite3"))
    _ok(litkit(shared, "--init-indices-only", "--faiss-writer", *FLAT))

    def run_local(name):
        local = tmp_path / name
        (local / "sqlite").mkdir(parents=True)
        (local / "emb_segments").mkdir()
        with producer_shard_lock(sql, 0):
            assert handoff.prepare_local_shard(local, shared, 0)
            _ok(litkit(local, *produce))
            handoff.copy_handoff(local, shared, 0)
        return local

    retained = run_local("first-node")
    write_tar(tars / "b.tar", {"b.xml": jats(title="B")})
    if newer_local:
        run_local("second-node")
    else:
        _ok(litkit(shared, *produce))
    with producer_shard_lock(sql, 0):
        assert not handoff.prepare_local_shard(retained, shared, 0)
        with pytest.raises(RuntimeError, match="Shared progress changed"):
            handoff.copy_handoff(retained, shared, 0)
    _ok(litkit(shared, *produce))  # The cluster script falls back to shared storage.
    _ok(litkit(shared, "--consume-only", "--faiss-writer"))
    with _db(shared) as db:
        assert db.execute(
            "SELECT title FROM papers WHERE in_index=1 ORDER BY title"
        ).fetchall() == [("A",), ("B",)]
    assert _ntotal(shared, "papers.faiss") == 2
    assert not list((shared / "emb_segments").glob("*.unresolved.*"))
    # A requeue can land on a node whose cleanup removed only the database.
    (retained / "sqlite" / "litkit_shard_00.sqlite3").unlink()
    assert list((retained / "emb_segments").glob("*.npz"))
    with producer_shard_lock(sql, 0):
        assert not handoff.prepare_local_shard(retained, shared, 0)
    assert not list((shared / "emb_segments").glob("*.npz"))


@pytest.mark.parametrize("stale", ["segments", "sqlite", "checkpoint", "merged_segments"])
def test_producer_and_consumer_reject_mixed_batch_snapshots(
    isolated_env, tmp_path, monkeypatch, stale
):
    from litkit.db import merge_shard_databases
    from litkit.db.handoff import prepare_local_shard

    ws = isolated_env
    tars = tmp_path / "tars"
    tars.mkdir()
    monkeypatch.setenv("FAKE_EMBED_DIM", "768")
    _ok(litkit(ws, "--init-indices-only", "--faiss-writer", *FLAT))
    produce = ["--build-only", "--embed-producer", "--tar-dir", str(tars)]
    consume = ["--consume-only", "--faiss-writer"]
    write_tar(tars / "a.tar", {"a.xml": jats(title="First")})
    _ok(litkit(ws, *produce))
    paths = {
        "sqlite": ws / "sqlite" / "litkit_shard_00.sqlite3",
        "checkpoint": ws / "sqlite" / "build_checkpoint_shard_00.json",
        "segments": ws / "emb_segments",
    }
    current = paths["segments" if stale == "merged_segments" else stale]
    old = tmp_path / "old"
    if current.is_dir():
        shutil.copytree(current, old)
    else:
        shutil.copyfile(current, old)
    write_tar(tars / "b.tar", {"b.xml": jats(title="Second")})
    _ok(litkit(ws, *produce))
    if stale == "merged_segments":
        paths["checkpoint"].unlink()
        with _db(ws) as db:
            assert merge_shard_databases(db)["papers"] == 2
    latest = current.rename(tmp_path / "latest")
    old.rename(current)
    for mode in (consume, produce):  # Starting a producer clears its old completion marker.
        failed = litkit(ws, *mode)
        assert failed.returncode != 0 and "different batches" in failed.stderr
        if stale != "merged_segments":
            assert paths["sqlite"].is_file()
        assert _count(ws, "SELECT COUNT(*) FROM papers WHERE in_index=1") == 0
    current.rename(old)
    latest.rename(current)
    # The matching shard can also restore a missing JSON checkpoint from SQLite.
    if stale != "merged_segments":
        paths["checkpoint"].unlink()
    fresh = tmp_path / "new-node"
    (fresh / "sqlite").mkdir(parents=True)
    (fresh / "emb_segments").mkdir()
    assert not prepare_local_shard(fresh, ws, 0)
    _ok(litkit(ws, *produce))
    assert len(json.loads(paths["checkpoint"].read_text())["build_stream"]) == 2
    _ok(litkit(ws, *consume))
    assert (
        _ntotal(ws, "papers.faiss")
        == _count(ws, "SELECT COUNT(*) FROM papers WHERE in_index=1")
        == 2
    )


@pytest.mark.parametrize("already_copied", [False, True])
def test_requeued_handoff_checks_shared_segment_revision(
    isolated_env, tmp_path, monkeypatch, already_copied
):
    from litkit.db.handoff import copy_handoff, prepare_local_shard

    shared = isolated_env
    segments = shared / "emb_segments"
    tars = tmp_path / "archives"
    tars.mkdir()
    produce = ["--build-only", "--embed-producer", "--tar-dir", str(tars)]
    monkeypatch.setenv("FAKE_EMBED_DIM", "768")
    _ok(litkit(shared, "--init-indices-only", "--faiss-writer", *FLAT))
    for title in ("A", "B"):
        write_tar(tars / f"{title}.tar", {f"{title}.xml": jats(title=title)})
        _ok(litkit(shared, *produce))
        if title == "A":
            old = shutil.copytree(segments, tmp_path / "old-segments")
    local = tmp_path / "local"
    (local / "sqlite").mkdir(parents=True)
    (local / "emb_segments").mkdir()
    assert prepare_local_shard(local, shared, 0)
    write_tar(tars / "C.tar", {"C.xml": jats(title="C")})
    _ok(litkit(local, *produce))
    if already_copied:
        copy_handoff(local, shared, 0)

    matching = segments.rename(tmp_path / "matching-segments")
    old.rename(segments)
    with pytest.raises(RuntimeError, match="different batches"):
        prepare_local_shard(local, shared, 0)
    with pytest.raises(RuntimeError, match="different batches"):
        copy_handoff(local, shared, 0)
    segments.rename(old)
    matching.rename(segments)
    copy_handoff(local, shared, 0)
    _ok(litkit(shared, "--faiss-writer", "--consume-only"))
    assert (
        _count(shared, "SELECT COUNT(*) FROM papers WHERE in_index=1")
        == _ntotal(shared, "papers.faiss")
        == 3
    )


@pytest.mark.parametrize("invalid_source", ["pending", "stale-marker"])
def test_matching_transfer_receipt_checks_retained_source(
    isolated_env, tmp_path, monkeypatch, invalid_source
):
    from litkit.db.handoff import copy_handoff

    shared = isolated_env
    local, tars = tmp_path / "local", tmp_path / "archives"
    tars.mkdir()
    write_tar(tars / "a.tar", {"a.xml": jats(title="A")})
    monkeypatch.setenv("FAKE_EMBED_DIM", "768")
    _ok(litkit(shared, "--init-indices-only", "--faiss-writer", *FLAT))
    produce = ["--build-only", "--embed-producer", "--tar-dir", str(tars)]
    _ok(litkit(local, *produce))
    copy_handoff(local, shared, 0)
    final_done = shared / "emb_segments" / "producer_0.done"
    old_marker = final_done.read_bytes()
    final_done.unlink()
    if invalid_source == "pending":
        write_tar(tars / "b.tar", {"b.xml": jats(title="B")})
        interrupt = """
import os, runpy, sys
from pathlib import Path
replace = Path.replace
def stop(src, dst):
    if src.name.startswith("paper_seg_"):
        os._exit(86)
    return replace(src, dst)
Path.replace = stop
sys.argv = sys.argv[1:]
runpy.run_path(sys.argv[0], run_name="__main__")
"""
        failed = subprocess.run(
            [sys.executable, "-c", interrupt, str(RUNNER), *produce],
            env=dict(os.environ, LITKIT_WORKSPACE=str(local)),
            timeout=30,
        )
        assert failed.returncode == 86
        # Even if an old marker is copied back alongside the interrupted shard,
        # its matching transfer receipt cannot acknowledge unpublished new work.
        (local / "emb_segments" / final_done.name).write_bytes(old_marker)
        message = "pending publication"
    else:
        next((local / "emb_segments").glob(".litkit-output-*-chunks")).write_text("stale")
        message = "different batches"
    with pytest.raises(RuntimeError, match=message):
        copy_handoff(local, shared, 0)
    assert not final_done.exists()
    assert (local / "sqlite" / "litkit_shard_00.sqlite3").is_file()


def test_node_local_transfer_includes_verified_legacy_files_and_claims(
    isolated_env, tmp_path, monkeypatch
):
    from contextlib import closing

    from litkit.db import handoff

    shared, local = isolated_env, tmp_path / "node"
    archives = tmp_path / "archives"
    archives.mkdir()
    first = archives / "a.tar"
    write_tar(first, {"a.xml": jats(title="Historical")})
    monkeypatch.setenv("FAKE_EMBED_DIM", "768")
    _ok(litkit(shared, "--init-indices-only", "--faiss-writer", *FLAT))
    produce = ["--build-only", "--embed-producer", "--tar-dir", str(archives)]
    _ok(litkit(local, *produce))
    with closing(sqlite3.connect(local / "sqlite" / "litkit_shard_00.sqlite3")) as old:
        old.execute("DROP TABLE ingest_publication")
        old.execute("DROP TABLE ingest_checkpoint")
        old.commit()
    checkpoint = local / "sqlite" / "build_checkpoint_shard_00.json"
    checkpoint.write_text(json.dumps({"build_stream": {str(first): 1}}))
    source = local / "emb_segments"
    for marker in source.glob(".litkit-output-*"):
        marker.unlink()
    paper = next(source.glob("paper_seg_*.npz")).rename(source / "papers_sh00_1700000000_00000.npz")
    claim = next(source.glob("chunk_seg_*.npz")).rename(
        source / "chunks_sh00_1700000000_00000.npz.ingesting"
    )
    other = source / "papers_sh01_1700000000_00000.npz"
    other.write_bytes(b"owned by another shard")
    assert handoff.prepare_local_shard(local, shared, 0)
    write_tar(archives / "b.tar", {"b.xml": jats(title="Current")})
    _ok(litkit(local, *produce))
    pending = source / "paper_seg_0_5_unsaved_pending.npz"
    pending.touch()
    transfer = [sys.executable, "-I", handoff.__file__, "copy", str(local), str(shared), "0"]
    _ok(subprocess.run(transfer, capture_output=True, text=True, timeout=30))
    dest = shared / "emb_segments"
    assert (dest / paper.name).is_file() and (dest / claim.name).is_file()
    assert not (dest / other.name).exists() and not (dest / pending.name).exists()
    _ok(litkit(shared, "--consume-only", "--faiss-writer"))
    for table in ("papers", "chunks"):
        indexed = _count(shared, f"SELECT COUNT(*) FROM {table} WHERE in_index=1")
        assert indexed == _ntotal(shared, f"{table}.faiss") == 2
    _ok(subprocess.run(transfer, capture_output=True, text=True, timeout=30))
    assert not (dest / paper.name).exists() and not (dest / claim.name).exists()


def test_cluster_host_without_sqlite_backup_selects_shared_storage(
    isolated_env, corpus_dir, tmp_path, monkeypatch
):
    from litkit.db import handoff

    shared = isolated_env
    local = tmp_path / "old-host"
    monkeypatch.setenv("FAKE_EMBED_DIM", "768")
    _ok(litkit(shared, "--init-indices-only", "--faiss-writer", *FLAT))
    script = """
import runpy, sqlite3, sys
sqlite3.Connection = type("LegacyConnection", (), {})
sys.argv = sys.argv[1:]
runpy.run_path(sys.argv[0], run_name="__main__")
"""
    prep = subprocess.run(
        [
            sys.executable,
            "-I",
            "-c",
            script,
            handoff.__file__,
            "prepare",
            str(local),
            str(shared),
            "0",
        ],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert _ok(prep).stdout.strip() == "shared"
    assert "SQLite backup" in prep.stderr and not local.exists()
    _ok(litkit(shared, "--build-only", "--embed-producer", "--tar-dir", str(corpus_dir)))
    _ok(litkit(shared, "--consume-only", "--faiss-writer"))
    assert _ntotal(shared, "papers.faiss") == EXPECTED_PAPERS


@pytest.mark.parametrize("num_shards", [1, 2])
def test_cluster_bootstrap_preserves_existing_indices(
    isolated_env, corpus_dir, monkeypatch, num_shards
):
    ws = isolated_env
    monkeypatch.setenv("FAKE_EMBED_DIM", "768")
    bootstrap = ["--init-indices-only", "--faiss-writer", *FLAT]
    _ok(litkit(ws, *bootstrap))
    paper = ws / "indices" / "papers.faiss"
    chunk = ws / "indices" / "chunks.faiss"
    chunk.unlink()  # A bootstrap interrupted between its two saves can resume.
    _ok(litkit(ws, *bootstrap))
    assert _ntotal(ws, "chunks.faiss") == 0

    shards = ["--num-shards", str(num_shards)]
    for shard in range(num_shards):
        _ok(
            litkit(
                ws,
                "--build-only",
                "--embed-producer",
                "--tar-dir",
                str(corpus_dir),
                "--shard-id",
                str(shard),
                *shards,
            )
        )
    _ok(litkit(ws, "--consume-only", "--faiss-writer", *shards))
    assert _ntotal(ws, "papers.faiss") == EXPECTED_PAPERS
    assert _ntotal(ws, "chunks.faiss") == EXPECTED_CHUNKS
    meta = ws / "emb_segments" / "build_meta.json"
    expected = [path.read_bytes() for path in (paper, chunk, meta)]
    _ok(litkit(ws, *bootstrap))  # The cluster script omits shard flags on resubmission.
    assert [path.read_bytes() for path in (paper, chunk, meta)] == expected

    chunk.unlink()
    failed = litkit(ws, *bootstrap)
    assert failed.returncode != 0 and "SQLite records indexed chunks" in failed.stderr
    assert paper.read_bytes() == expected[0] and not chunk.exists()


@pytest.mark.parametrize("already_indexed", [None, "papers", "chunks"])
def test_producer_repairs_sqlite_only_worker_rows(
    isolated_env, corpus_dir, monkeypatch, already_indexed
):
    from contextlib import closing

    import numpy as np

    from conftest import FakeEmbedder

    ws = isolated_env
    monkeypatch.setenv("FAKE_EMBED_DIM", "768")
    _ok(litkit(ws, "--init-indices-only", "--faiss-writer", *FLAT))
    build = ["--build-only", "--tar-dir", str(corpus_dir)]
    _ok(litkit(ws, *build))  # Documented non-writer worker populates SQLite only.
    if already_indexed:
        table = already_indexed
        column = "title || ' ' || abstract" if table == "papers" else "text"
        with closing(_db(ws)) as db:
            rows = db.execute(f"SELECT id, {column} FROM {table} ORDER BY id").fetchall()
            path = ws / "indices" / f"{table}.faiss"
            index = faiss_load(path)
            index.add_with_ids(
                FakeEmbedder(768).encode([text for _, text in rows]),
                np.array([i for i, _ in rows], dtype=np.int64),
            )
            faiss.write_index(index, str(path))
            db.execute(f"UPDATE {table} SET in_index=1")
            db.commit()
    _ok(litkit(ws, *build, "--embed-producer"))
    _ok(litkit(ws, "--consume-only", "--faiss-writer"))
    with closing(_db(ws)) as db:
        for table, count in (("papers", EXPECTED_PAPERS), ("chunks", EXPECTED_CHUNKS)):
            ids = [
                row[0] for row in db.execute(f"SELECT id FROM {table} WHERE in_index=1 ORDER BY id")
            ]
            assert len(ids) == count
            index = faiss_load(ws / "indices" / f"{table}.faiss")
            assert sorted(faiss.vector_to_array(index.id_map)) == ids


def test_rebuild_preserves_only_indexed_copy_of_retained_shard(
    isolated_env, corpus_dir, monkeypatch
):
    from contextlib import closing

    from litkit.db import merge_shard_databases

    ws = isolated_env
    write_tar(corpus_dir / "b.tar", {"b.xml": jats(title="Second archive")})
    monkeypatch.setenv("FAKE_EMBED_DIM", "768")
    shards = ["--num-shards", "2"]
    build = ["--build-only", "--tar-dir", str(corpus_dir), *shards, *FLAT]
    _ok(litkit(ws, "--init-indices-only", "--faiss-writer", *shards, *FLAT))
    for shard in ("0", "1"):
        _ok(litkit(ws, *build, "--embed-producer", "--shard-id", shard))
    with closing(_db(ws)) as db:
        merge_shard_databases(db, delete_after_merge=False, segment_dir=ws / "emb_segments")
    _ok(litkit(ws, *build, "--faiss-writer", "--consume-segments"))
    before = [(ws / "indices" / name).read_bytes() for name in ("papers.faiss", "chunks.faiss")]
    rebuild = [*build, "--faiss-writer", "--rebuild", "--force-rebuild"]
    failed = litkit(ws, *rebuild)
    assert failed.returncode != 0 and "depends on vectors in the current indices" in failed.stderr
    assert [
        (ws / "indices" / name).read_bytes() for name in ("papers.faiss", "chunks.faiss")
    ] == before
    _ok(litkit(ws, "--consume-only", "--faiss-writer", *shards))
    _ok(litkit(ws, *rebuild))
    for shard in ("0", "1"):
        _ok(litkit(ws, *build, "--embed-producer", "--shard-id", shard))
    _ok(litkit(ws, "--consume-only", "--faiss-writer", *shards))
    assert _ntotal(ws, "papers.faiss") == EXPECTED_PAPERS + 1
    assert _ntotal(ws, "chunks.faiss") == EXPECTED_CHUNKS + 1


def test_incremental_producers_after_forced_writer_rebuild(isolated_env, corpus_dir, monkeypatch):
    from contextlib import closing

    ws = isolated_env
    monkeypatch.setenv("FAKE_EMBED_DIM", "768")
    shard_args = ["--num-shards", "2"]
    writer = ["--faiss-writer", *shard_args, *FLAT]
    produce = ["--build-only", "--embed-producer", "--tar-dir", str(corpus_dir), *shard_args]
    consume = ["--consume-only", *writer]
    rebuild = [
        "--build-only",
        "--rebuild",
        "--force-rebuild",
        "--tar-dir",
        str(corpus_dir),
        *writer,
    ]
    _ok(litkit(ws, "--init-indices-only", *writer))
    for shard in ("0", "1"):
        _ok(litkit(ws, *produce, "--shard-id", shard))
    _ok(litkit(ws, *consume))
    checkpoint = ws / "sqlite" / "build_checkpoint_shard_00.json"
    before = json.loads(checkpoint.read_bytes())
    with closing(_db(ws)) as db:
        db.execute(
            "CREATE TRIGGER stop_reset BEFORE DELETE ON merged_shard_checkpoints "
            "BEGIN SELECT RAISE(ABORT, 'interrupted reset'); END"
        )
    failed = litkit(ws, *rebuild)
    assert failed.returncode != 0 and "interrupted reset" in failed.stderr
    assert not checkpoint.exists()
    with closing(_db(ws)) as db:
        restored = db.execute(
            "SELECT checkpoint FROM merged_shard_checkpoints WHERE shard_id=0"
        ).fetchone()
        assert json.loads(restored[0]) == before
        db.execute("DROP TRIGGER stop_reset")
    for shard in ("0", "1"):
        _ok(litkit(ws, *produce, "--shard-id", shard))
    assert json.loads(checkpoint.read_bytes())["producer_revision"] == before["producer_revision"]
    _ok(litkit(ws, *consume))
    assert _ntotal(ws, "papers.faiss") == EXPECTED_PAPERS
    _ok(litkit(ws, *rebuild))
    assert not checkpoint.exists()
    assert _count(ws, "SELECT COUNT(*) FROM merged_shard_checkpoints") == 0

    write_tar(corpus_dir / "b.tar", {"new.xml": jats(title="Incremental paper")})
    for shard in ("0", "1"):
        _ok(litkit(ws, *produce, "--shard-id", shard))
    _ok(litkit(ws, *consume))
    with closing(_db(ws)) as db:
        for table, expected in (("papers", EXPECTED_PAPERS + 1), ("chunks", EXPECTED_CHUNKS + 1)):
            rows = db.execute(f"SELECT id, in_index FROM {table} ORDER BY id").fetchall()
            assert len(rows) == expected and all(flag for _, flag in rows)
            index = faiss_load(ws / "indices" / f"{table}.faiss")
            assert sorted(faiss.vector_to_array(index.id_map)) == [row[0] for row in rows]


@pytest.mark.parametrize("interruption", ["before-commit", "before-publish", "after-commit"])
def test_two_producers_resume_after_process_exit(
    isolated_env, corpus_dir, monkeypatch, interruption
):
    from litkit.segments.checkpoint import load_checkpoint
    from litkit.segments.metadata import has_segment_files

    ws = isolated_env
    write_tar(corpus_dir / "b.tar", {"notes.xml": jats(title="Instrument notes")})
    # --init-indices-only creates 768-dimensional indices.
    monkeypatch.setenv("FAKE_EMBED_DIM", "768")
    _ok(litkit(ws, "--init-indices-only", "--faiss-writer", "--num-shards", "2", *FLAT))
    args = [
        "--build-only",
        "--embed-producer",
        "--tar-dir",
        str(corpus_dir),
        "--num-shards",
        "2",
        "--paper-batch",
        "1",
    ]
    # os._exit bypasses Python cleanup and SQLite context managers.
    crash = """
import os, runpy, sys
from pathlib import Path
from litkit.segments.writer import SegmentWriter
runner, point = sys.argv[1:3]
sys.argv = [runner, *sys.argv[3:]]
if point == "before-commit":
    stage = SegmentWriter.stage
    def stop_after_write(self, *args, **kwargs):
        stage(self, *args, **kwargs)
        os._exit(86)
    SegmentWriter.stage = stop_after_write
else:
    replace = Path.replace
    def stop_after_rename(self, target):
        if point == "before-publish" and self.name.startswith("paper_seg_"):
            os._exit(86)
        result = replace(self, target)
        if self.name.startswith("paper_seg_"):
            os._exit(86)
        return result
    Path.replace = stop_after_rename
runpy.run_path(runner, run_name="__main__")
"""
    proc = subprocess.run(
        [sys.executable, "-c", crash, str(RUNNER), interruption, *args, "--shard-id", "0"],
        env=dict(os.environ, LITKIT_WORKSPACE=str(ws)),
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert proc.returncode == 86, proc.stderr
    seg_dir = ws / "emb_segments"
    checkpoint = ws / "sqlite" / "build_checkpoint.json"
    assert has_segment_files(seg_dir) == (interruption == "after-commit")
    assert load_checkpoint(checkpoint, 0) == {}
    assert not (seg_dir / "producer_0.done").exists()

    if interruption == "before-commit":
        from contextlib import closing

        from litkit.db import merge_shard_databases

        with closing(_db(ws)) as main:
            with pytest.raises(RuntimeError, match="unfinished batch publication or cleanup"):
                merge_shard_databases(main)
        assert (ws / "sqlite" / "litkit_shard_00.sqlite3").is_file()

    if interruption == "before-publish":
        blocked = litkit(
            ws,
            "--build-only",
            "--faiss-writer",
            "--rebuild",
            "--num-shards",
            "2",
            "--tar-dir",
            str(corpus_dir),
            *FLAT,
        )
        assert blocked.returncode != 0
        assert "committed batch awaiting publication" in blocked.stderr
        assert "Rerun the interrupted producer" in blocked.stderr
        # Stale completion markers must not let the consumer delete the journal.
        markers = [seg_dir / f"producer_{shard}.done" for shard in (0, 1)]
        for marker in markers:
            marker.touch()
        consume = litkit(
            ws, "--build-only", "--consume-only", "--faiss-writer", "--num-shards", "2"
        )
        assert consume.returncode != 0
        assert "unfinished batch publication or cleanup" in consume.stderr
        for marker in markers:
            marker.unlink()

    _ok(litkit(ws, *args, "--shard-id", "1"))
    _ok(litkit(ws, *args, "--shard-id", "0"))
    assert not list(seg_dir.glob(".litkit-batch-*"))
    _ok(litkit(ws, "--build-only", "--consume-only", "--faiss-writer", "--num-shards", "2"))
    assert not has_segment_files(seg_dir)
    with _db(ws) as conn:
        for table, expected in [("papers", 4), ("chunks", 7)]:
            ids = [r[0] for r in conn.execute(f"SELECT id FROM {table} ORDER BY id")]
            assert len(ids) == expected
            assert conn.execute(f"SELECT SUM(in_index) FROM {table}").fetchone() == (expected,)
            index = faiss_load(ws / "indices" / f"{table}.faiss")
            assert sorted(faiss.vector_to_array(index.id_map)) == ids


@pytest.mark.parametrize("paper_index", ["flat", "hnsw"])
def test_rebuild_keeps_one_vector_for_a_paper_alias_across_tars(
    isolated_env, tiny_corpus, paper_index
):
    _ok(
        litkit(
            isolated_env,
            "--build-only",
            "--faiss-writer",
            "--rebuild",
            "--tar-dir",
            str(tiny_corpus),
            *_index_args(paper_index),
        )
    )
    with _db(isolated_env) as conn:
        ids = [row[0] for row in conn.execute("SELECT id FROM papers ORDER BY id")]
    index = faiss_load(isolated_env / "indices" / "papers.faiss")
    assert sorted(faiss.vector_to_array(index.id_map)) == ids


def test_consumer_finishes_merge_before_next_producer_opens_shard(
    isolated_env, tmp_path, monkeypatch
):
    import time

    ws = isolated_env
    tars = tmp_path / "tars"
    tars.mkdir()
    write_tar(tars / "a.tar", {"a.xml": jats(title="First paper")})
    monkeypatch.setenv("FAKE_EMBED_DIM", "768")
    _ok(litkit(ws, "--init-indices-only", "--faiss-writer", *FLAT))
    produce = ["--build-only", "--embed-producer", "--tar-dir", str(tars)]
    consume = ["--build-only", "--consume-only", "--faiss-writer"]
    _ok(litkit(ws, *produce))
    write_tar(tars / "b.tar", {"b.xml": jats(title="Second paper")})

    # Rendezvous at the preflight/merge boundary and at the next producer's
    # first lock attempt. Both processes use the ordinary CLI and real SQLite.
    hook = """
import os, runpy, sys, time
from pathlib import Path
from litkit import cli
from litkit.db import sharding
runner, root, role = sys.argv[1:4]
root = Path(root)
sys.argv = [runner, *sys.argv[4:]]
if role == "consumer":
    inspect = sharding.unpublished_shards
    def pause_after_check(shards, **options):
        result = inspect(shards, **options)
        (root / "checked").touch()
        deadline = time.monotonic() + 20
        while not (root / "contending").exists():
            if time.monotonic() >= deadline:
                raise RuntimeError("producer did not reach the lock")
            time.sleep(0.02)
        return result
    sharding.unpublished_shards = pause_after_check
else:
    class ContendingLock(cli.FileLock):
        def __enter__(self):
            if self.path.name == "producer-admission.lock":
                (root / "contending").touch()
            return super().__enter__()
    cli.FileLock = ContendingLock
runpy.run_path(runner, run_name="__main__")
"""
    args = [sys.executable, "-c", hook, str(RUNNER), str(tmp_path)]
    env = dict(os.environ, LITKIT_WORKSPACE=str(ws))
    with subprocess.Popen(
        args + ["consumer", *consume],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    ) as consumer:
        deadline = time.monotonic() + 20
        while not (tmp_path / "checked").exists():
            if consumer.poll() is not None or time.monotonic() >= deadline:
                consumer.kill()
                pytest.fail(f"consumer preflight failed: {consumer.communicate()[1]}")
            time.sleep(0.02)
        next_producer = subprocess.run(
            args + ["producer", *produce], env=env, capture_output=True, text=True, timeout=40
        )
        _, errors = consumer.communicate(timeout=30)
        assert consumer.returncode == 0, errors
        _ok(next_producer)

    assert _ntotal(ws, "papers.faiss") == 1
    _ok(litkit(ws, *consume))
    with _db(ws) as conn:
        rows = conn.execute("SELECT id, title FROM papers ORDER BY id").fetchall()
    assert [title for _, title in rows] == ["First paper", "Second paper"]
    index = faiss_load(ws / "indices" / "papers.faiss")
    assert sorted(faiss.vector_to_array(index.id_map)) == [pid for pid, _ in rows]


@pytest.mark.parametrize("extension", [".tar", ".tar.gz"])
def test_cli_indexes_equations_and_bounded_tables_with_physical_pages(
    isolated_env, tmp_path, extension
):
    from litkit.retrieval import get_chunks

    tars = tmp_path / "tars"
    tars.mkdir()
    doc = """<article>
      <front><article-meta>
        <article-id pub-id-type="publisher-id" specific-use="corpus-source">manuals/reactor.pdf</article-id>
        <title-group><article-title>Reactor Safety Manual</article-title></title-group>
        <abstract><p>Overview of operational limits.</p></abstract>
      </article-meta></front>
      <body>
        <sec sec-type="page" id="page-2"><label>2</label>
          <p>Thermal power balance follows:</p>
          <disp-formula><tex-math>$$Q = \\dot{m} c_p \\Delta T$$</tex-math></disp-formula>
        </sec>
        <sec sec-type="page" id="page-5"><label>5</label>
          <table-wrap>
            <label>Table 2</label>
            <caption><title>Coolant Trip Setpoints</title></caption>
            <table>
              <thead><tr><th>Zone</th><th>Trip Limit</th></tr></thead>
              <tbody>
                <tr><td>Primary Loop</td><td>612 Kelvin</td></tr>
                <tr><td>Secondary Loop</td><td>485 Kelvin</td></tr>
              </tbody>
            </table>
          </table-wrap>
        </sec>
      </body>
    </article>"""
    write_tar(tars / ("manual" + extension), {"reactor.xml": doc})

    # Default build excludes tables (PMC OA guardrail) while keeping equations + page numbers.
    ws_default = isolated_env / "default"
    _ok(
        litkit(
            ws_default, "--build-only", "--faiss-writer", "--rebuild", "--tar-dir", str(tars), *FLAT
        )
    )
    with _db(ws_default) as conn:
        ids = [r[0] for r in conn.execute("SELECT id FROM chunks ORDER BY ord")]
        rows = get_chunks(conn, ids)
    assert any(r["page"] == 2 and "$$Q = \\dot{m} c_p \\Delta T$$" in r["text"] for r in rows)
    assert all("612 Kelvin" not in r["text"] for r in rows)

    # --include-tables indexes linearized tables attributed to physical page 5 and queryable.
    ws_tables = isolated_env / "with_tables"
    _ok(
        litkit(
            ws_tables,
            "--build-only",
            "--faiss-writer",
            "--rebuild",
            "--include-tables",
            "--max-table-chars",
            "1500",
            "--tar-dir",
            str(tars),
            *FLAT,
        )
    )
    with _db(ws_tables) as conn:
        ids = [r[0] for r in conn.execute("SELECT id FROM chunks ORDER BY ord")]
        rows = get_chunks(conn, ids)
    assert any(
        r["source_path"] == "manuals/reactor.pdf"
        and r["page"] == 5
        and "612 Kelvin" in r["text"]
        and "| Primary Loop | 612 Kelvin |" in r["text"]
        for r in rows
    )
    proc = _ok(
        litkit(ws_tables, "--no-llm", "What is the Primary Loop Coolant Trip Setpoints limit?")
    )
    assert "612 Kelvin" in proc.stdout

    # Invalid --max-table-chars fails fast.
    bad = litkit(
        ws_tables,
        "--build-only",
        "--faiss-writer",
        "--max-table-chars",
        "0",
        "--tar-dir",
        str(tars),
    )
    assert bad.returncode != 0
    assert "--max-table-chars" in bad.stderr


def test_small_non_academic_corpus_passes_all_documents_to_stage2(isolated_env, tmp_path):
    tars = tmp_path / "tars"
    tars.mkdir()
    # Target policy document has a generic opening excerpt with zero overlap with the query,
    # while the concrete requirement lives deep in page 9.
    policy = """<article>
      <front><article-meta>
        <article-id pub-id-type="publisher-id" specific-use="corpus-source">policy/badge.pdf</article-id>
        <title-group><article-title>Administrative Directive 402</article-title></title-group>
        <abstract abstract-type="excerpt"><p>General guidance approved by management.</p></abstract>
      </article-meta></front>
      <body>
        <sec sec-type="page"><label>9</label>
          <p>Visitors must wear a dosimeter badge inside the tritium vault at all times.</p>
        </sec>
      </body>
    </article>"""
    distractor = jats(
        pmcid="PMC800001",
        title="Tritium vault architecture",
        abstract="Background overview of vault ventilation and badge readers.",
        paragraphs=["Unrelated architectural history paragraph."],
    )
    write_tar(tars / "policy.tar", {"badge.xml": policy, "other.xml": distractor})
    _ok(
        litkit(
            isolated_env,
            "--build-only",
            "--faiss-writer",
            "--rebuild",
            "--tar-dir",
            str(tars),
            *FLAT,
        )
    )

    # Default top_papers (500) exceeds corpus size (2): Stage 1 passes ALL documents to Stage 2
    # without even instantiating SPECTER2.
    monkeypatch_env = dict(
        os.environ, LITKIT_WORKSPACE=str(isolated_env), FAKE_FORBID_PAPER_EMBEDDER="1"
    )
    proc = _ok(
        subprocess.run(
            [sys.executable, str(RUNNER), "--no-llm", "When must visitors wear a dosimeter badge?"],
            env=monkeypatch_env,
            capture_output=True,
            text=True,
            timeout=120,
        )
    )
    assert "passing all documents to Stage 2" in proc.stderr
    assert "dosimeter badge inside the tritium vault" in proc.stdout


@pytest.mark.parametrize("stage1_mode", ["mpnet", "none"])
def test_workspace_stage1_mode_single_node_lifecycle(
    isolated_env, corpus_dir, monkeypatch, stage1_mode
):
    from litkit.db import get_recorded_stage1_mode

    ws = isolated_env
    # Neither mpnet nor none may ever instantiate SPECTER2 (make_paper_embedder).
    monkeypatch.setenv("FAKE_FORBID_PAPER_EMBEDDER", "1")
    build = ["--build-only", "--faiss-writer", "--tar-dir", str(corpus_dir), *FLAT]
    _ok(litkit(ws, "--rebuild", "--stage1-mode", stage1_mode, *build))

    with _db(ws) as conn:
        assert get_recorded_stage1_mode(conn) == stage1_mode

    paper_index_path = ws / "indices" / "papers.faiss"
    if stage1_mode == "none":
        assert not paper_index_path.exists()
        assert _count(ws, "SELECT COUNT(*) FROM papers WHERE in_index=1") == 0
    else:
        assert paper_index_path.exists()
        assert _ntotal(ws, "papers.faiss") == EXPECTED_PAPERS
    assert _ntotal(ws, "chunks.faiss") == EXPECTED_CHUNKS

    # Query inherits workspace stage1_mode automatically without repeating --stage1-mode.
    question, title = QUESTIONS[1]
    proc = _ok(litkit(ws, "--no-llm", "--top-papers", "1", "--per-paper-cap", "0", question))
    assert title in proc.stdout
    assert CORPUS["egfr"]["paragraphs"][0] in proc.stdout

    # --update and --reconcile-only inherit stored stage1_mode cleanly.
    _ok(litkit(ws, "--update", *build))
    _ok(litkit(ws, "--reconcile-only"))

    # Switching stage1_mode without --rebuild fails fast.
    other = "specter2"
    conflict = litkit(ws, "--update", "--stage1-mode", other, *build)
    assert conflict.returncode != 0
    assert "without --rebuild" in conflict.stderr

    # Querying with an incompatible Stage-1 embedder mode fails fast.
    bad_query = litkit(ws, "--no-llm", "--stage1-mode", other, question)
    assert bad_query.returncode != 0
    assert "cannot query Stage 1" in bad_query.stderr

    # Explicit --stage1-mode none at query time is always allowed on an mpnet workspace.
    if stage1_mode == "mpnet":
        direct = _ok(litkit(ws, "--no-llm", "--stage1-mode", "none", question))
        assert CORPUS["egfr"]["paragraphs"][0] in direct.stdout


@pytest.mark.parametrize("stage1_mode", ["mpnet", "none"])
def test_workspace_stage1_mode_multi_node_producer_consumer(
    isolated_env, tmp_path, monkeypatch, stage1_mode
):
    from litkit.db import get_recorded_stage1_mode

    ws = isolated_env
    tars = tmp_path / "tars"
    tars.mkdir()
    write_tar(tars / "a.tar", {"hiv/PMC100001.nxml": jats(**CORPUS["hiv"])})
    write_tar(
        tars / "b.tar",
        {
            "egfr/PMC100002.nxml": jats(**CORPUS["egfr"]),
            "malaria/PMC100003.nxml": jats(**CORPUS["malaria"]),
        },
    )

    monkeypatch.setenv("FAKE_EMBED_DIM", "768")
    monkeypatch.setenv("FAKE_FORBID_PAPER_EMBEDDER", "1")
    _ok(
        litkit(
            ws,
            "--init-indices-only",
            "--faiss-writer",
            "--stage1-mode",
            stage1_mode,
            *FLAT,
        )
    )
    if stage1_mode == "none":
        assert not (ws / "indices" / "papers.faiss").exists()
    else:
        assert (ws / "indices" / "papers.faiss").exists()

    # Producers inherit stage1_mode from the bootstrapped main DB across 2 shards.
    for shard_id in (0, 1):
        _ok(
            litkit(
                ws,
                "--build-only",
                "--embed-producer",
                "--shard-id",
                str(shard_id),
                "--num-shards",
                "2",
                "--tar-dir",
                str(tars),
            )
        )
    if stage1_mode == "none":
        assert not list((ws / "emb_segments").glob("paper_seg_*.npz"))
        assert len(list((ws / "emb_segments").glob("chunk_seg_*.npz"))) >= 2

    # Conflicting --stage1-mode on --consume-only must fail fast.
    conflict = litkit(
        ws,
        "--build-only",
        "--consume-only",
        "--faiss-writer",
        "--num-shards",
        "2",
        "--stage1-mode",
        "specter2",
    )
    assert conflict.returncode != 0
    assert "cannot consume with" in conflict.stderr

    _ok(litkit(ws, "--build-only", "--consume-only", "--faiss-writer", "--num-shards", "2"))
    with _db(ws) as conn:
        assert get_recorded_stage1_mode(conn) == stage1_mode
        assert conn.execute("SELECT COUNT(*) FROM chunks WHERE in_index=0").fetchone()[0] == 0
    assert _ntotal(ws, "chunks.faiss") == EXPECTED_CHUNKS
    if stage1_mode == "none":
        assert not (ws / "indices" / "papers.faiss").exists()
    else:
        assert _ntotal(ws, "papers.faiss") == EXPECTED_PAPERS

    question, title = QUESTIONS[0]
    proc = _ok(litkit(ws, "--no-llm", question))
    assert title in proc.stdout


def test_progressive_retrieval_cli_json_and_payload_bounds(tmp_path, monkeypatch):
    """ADR 0006 (#46): end-to-end build with metadata/sections and JSON retrieval CLIs."""
    tars = tmp_path / "tars"
    tars.mkdir()
    kras_xml = """<?xml version="1.0"?>
    <article article-type="research-article">
      <front>
        <journal-meta><journal-title-group><journal-title>Nature</journal-title></journal-title-group></journal-meta>
        <article-meta>
          <article-id pub-id-type="pmid">555001</article-id>
          <article-id pub-id-type="pmcid">PMC555001</article-id>
          <article-id pub-id-type="doi">10.1038/kras.2022.001</article-id>
          <title-group><article-title>KRAS G12C covalent binding kinetics</article-title></title-group>
          <contrib-group>
            <contrib contrib-type="author"><name><surname>Hlavacek</surname><given-names>William S.</given-names></name></contrib>
          </contrib-group>
          <pub-date pub-type="ppub"><year>2022</year></pub-date>
          <related-article related-article-type="retraction-forward"/>
          <abstract><p>Kinetic characterization of KRAS G12C with SOS1 and SHP-2 inhibitors.</p></abstract>
        </article-meta>
      </front>
      <body>
        <sec><title>Introduction</title><p>Mutant KRAS G12C signals through RAF and MAPK.</p></sec>
        <sec><title>Methods</title><p>SPR experiments determined Kd = 8 nM and k_off = 0.002 s^-1 for G12C.</p></sec>
        <sec><title>Results</title>
          <p>Co-targeting SHP-2 and SOS1 enhanced pathway suppression.</p>
          <table-wrap>
            <label>Table 2</label>
            <caption><title>Measured binding constants</title></caption>
            <table><thead><tr><th>Target</th><th>Kd</th></tr></thead><tbody><tr><td>G12C</td><td>8 nM</td></tr></tbody></table>
          </table-wrap>
        </sec>
      </body>
    </article>"""
    pdf_xml = """<?xml version="1.0"?>
    <article>
      <front><article-meta>
        <article-id pub-id-type="publisher-id" specific-use="corpus-source">notes/assay.pdf</article-id>
        <title-group><article-title>Assay Manual</article-title></title-group>
        <pub-date pub-type="ppub"><year>2020</year></pub-date>
      </article-meta></front>
      <body>
        <sec sec-type="page"><label>6</label>
          <p>Protocol for calibrating k_off measurements on page six.</p>
        </sec>
      </body>
    </article>"""
    write_tar(tars / "progressive.tar", {"kras.nxml": kras_xml, "assay.pdf.xml": pdf_xml})

    ws = tmp_path / "ws"
    _ok(
        litkit(
            ws,
            "--build-only",
            "--faiss-writer",
            "--include-tables",
            "--tar-dir",
            str(tars),
            *FLAT,
        )
    )

    # Pure-SQLite commands must NEVER touch either embedder.
    monkeypatch.setenv("FAKE_FORBID_PAPER_EMBEDDER", "1")
    monkeypatch.setenv("FAKE_FORBID_CHUNK_EMBEDDER", "1")

    # 1. search-papers --json with metadata filters
    p_proc = _ok(
        litkit(
            ws,
            "search-papers",
            "--year-from",
            "2021",
            "--author",
            "Hlavacek",
            "--doi",
            "10.1038/kras.2022.001",
            "--json",
        )
    )
    p_data = json.loads(p_proc.stdout)
    assert p_data["count"] == 1
    assert p_data["results"][0]["pmcid"] == "PMC555001"
    assert p_data["results"][0]["year"] == 2022
    assert p_data["results"][0]["journal"] == "Nature"
    assert p_data["results"][0]["chunk_count"] == 5

    # 2. search-passages --mode exact --section Methods --json
    s_proc = _ok(
        litkit(
            ws,
            "search-passages",
            "k_off",
            "--mode",
            "exact",
            "--section",
            "Methods",
            "--json",
        )
    )
    s_data = json.loads(s_proc.stdout)
    assert s_data["count"] == 1
    hit = s_data["results"][0]
    assert hit["section"] == "Methods"
    assert hit["citation_handle"] == "pmcid:PMC555001#chunk:1"

    # Exact mode across PDF yields file:...#p:6 handle
    pdf_proc = _ok(
        litkit(ws, "search-passages", "k_off", "--mode", "exact", "--limit", "5", "--json")
    )
    pdf_data = json.loads(pdf_proc.stdout)
    assert any(r["citation_handle"] == "file:notes/assay.pdf#p:6" for r in pdf_data["results"])

    # 3. chunk-context --window 1 --json
    ctx_proc = _ok(litkit(ws, "chunk-context", "PMC555001", "1", "--window", "1", "--json"))
    ctx_data = json.loads(ctx_proc.stdout)
    assert [c["ord"] for c in ctx_data["chunks"]] == [0, 1, 2]
    assert [c["section"] for c in ctx_data["chunks"]] == ["Introduction", "Methods", "Results"]
    assert ctx_data["has_prev"] is True
    assert ctx_data["has_next"] is True

    # 4. get-paper --section / --no-include-tables --json
    gp_proc = _ok(litkit(ws, "get-paper", "10.1038/kras.2022.001", "--no-include-tables", "--json"))
    gp_data = json.loads(gp_proc.stdout)
    assert gp_data["pmcid"] == "PMC555001"
    assert "Table 2" in gp_data["available_sections"]
    assert all(not c["is_table"] for c in gp_data["chunks"])

    # Structured JSON error on stderr for missing paper
    miss = litkit(ws, "get-paper", "PMC999999", "--json")
    assert miss.returncode == 3
    assert json.loads(miss.stderr)["error"]["code"] == "not_found"

    # Structured JSON error on stderr for unbuilt workspace (does not create dirs)
    empty_ws = tmp_path / "unbuilt_ws"
    unbuilt = litkit(empty_ws, "search-passages", "G12C", "--mode", "exact", "--json")
    assert unbuilt.returncode == 4
    assert json.loads(unbuilt.stderr)["error"]["code"] == "index_not_built"
    assert not (empty_ws / "sqlite").exists()

    # Hybrid and legacy retrieval commands use chunk embedder (still no paper embedder for small corpus)
    monkeypatch.delenv("FAKE_FORBID_CHUNK_EMBEDDER", raising=False)
    hyb_proc = _ok(
        litkit(
            ws,
            "search-passages",
            "G12C Kd",
            "--mode",
            "hybrid",
            "--limit",
            "2",
            "--max-chars",
            "120",
            "--json",
        )
    )
    hyb_data = json.loads(hyb_proc.stdout)
    assert 1 <= hyb_data["count"] <= 2
    assert sum(len(r["text"]) for r in hyb_data["results"]) <= 120

    # Legacy query CLI with --json --limit --max-chars
    leg_proc = _ok(
        litkit(ws, "KRAS G12C", "--no-llm", "--json", "--limit", "2", "--max-chars", "150")
    )
    leg_data = json.loads(leg_proc.stdout)
    assert 1 <= leg_data["count"] <= 2
    assert sum(len(r["text"]) for r in leg_data["results"]) <= 150
    assert all("citation_handle" in r for r in leg_data["results"])
    evidence = [r for r in leg_data["results"] if r["pmcid"] == "PMC555001"]
    assert evidence and all(r["retracted"] and "research" in r["types"] for r in evidence)
    packed = _ok(litkit(ws, "KRAS G12C", "--no-llm", "--limit", "2"))
    assert "RETRACTED" in packed.stdout
