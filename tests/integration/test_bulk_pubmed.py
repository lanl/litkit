"""PubMed baseline records coexist with OA full text in actual builds and releases."""

import gzip
import sqlite3
from contextlib import closing

import pytest
from lxml import etree
from test_batch_resume import Build
from test_build_and_query import _ok, litkit
from test_portable_vectors import MODELS

from conftest import FakeEmbedder, jats, pubmed_xml, write_tar
from litkit.build.ingest_loop import iter_tar_articles
from litkit.portable import articles
from litkit.portable.release import export_vectors
from litkit.portable.restore import rebuild_from_vectors
from litkit.portable.search import search_vectors


def bulk(*entries):
    root = etree.Element("PubmedArticleSet")
    for pmid, title, abstract in entries:
        root.append(etree.fromstring(pubmed_xml(pmid, title, abstract).encode())[0])
    return etree.tostring(root, encoding="utf-8")


A = ("710", "Tidal clocks", "An abstract about lunar rhythms.")
B = ("711", "Overlap in PubMed", "The abstract about the overlap.")
FULL = jats(
    pmid="711",
    pmcid="PMC811",
    title="Full text of overlap",
    abstract=B[2],
    paragraphs=["A distinctive full body passage about tides."],
)


@pytest.mark.parametrize("workers", [1, 4])
def test_multi_record_tar_preserves_distinct_stable_pmid_keys(tmp_path, workers):
    archive = write_tar(
        tmp_path / "mixed.tar", {"batch.xml": bulk(A, B).decode(), "jats.xml": FULL}
    )
    rows = [(m.name, meta["pmid"]) for m, meta in iter_tar_articles(archive, workers)]
    assert rows == [
        ("batch.xml#pmid=710", "710"),
        ("batch.xml#pmid=711", "711"),
        ("jats.xml", "711"),
    ]


@pytest.mark.parametrize("pubmed_first", [True, False])
def test_bulk_abstracts_survive_mixed_build_release_and_both_search_modes(
    tmp_path, monkeypatch, pubmed_first
):
    sources, workspace = tmp_path / "corpus", tmp_path / "workspace"
    sources.mkdir()
    pubmed = sources / ("a.xml.gz" if pubmed_first else "z.xml.gz")
    pubmed.write_bytes(gzip.compress(bulk(A, B)))
    write_tar(sources / ("z.tar" if pubmed_first else "a.tar"), {"full.xml": FULL})
    _ok(
        litkit(
            workspace,
            "--build-only",
            "--faiss-writer",
            "--tar-dir",
            str(sources),
            "--chunks-index",
            "flat",
            "--papers-index",
            "flat",
        )
    )

    def paper_rows(ws):
        with closing(sqlite3.connect(ws / "sqlite/litkit.sqlite3")) as db:
            return (
                db.execute(
                    "SELECT id,doc_id,pmid,pmcid,title,text_source FROM papers ORDER BY pmid"
                ).fetchall(),
                db.execute(
                    "SELECT p.pmid,c.id,c.ord,c.text FROM chunks c JOIN papers p ON p.id=c.paper_id ORDER BY p.pmid,c.ord"
                ).fetchall(),
            )

    papers, chunks = paper_rows(workspace)
    assert [r[2:] for r in papers] == [
        ("710", "", A[1], "pubmed"),
        ("711", "PMC811", "Full text of overlap", "jats-full-text"),
    ]
    assert any(row[0] == "710" and A[2] in row[3] for row in chunks)
    assert any(row[0] == "711" and "distinctive full body passage" in row[3] for row in chunks)
    release = tmp_path / "release"
    export_vectors(workspace, release, settings=MODELS)
    restored = tmp_path / "remote"
    monkeypatch.setattr(
        articles, "load_model", lambda *_: pytest.fail("unchanged bulk data was re-embedded")
    )
    assert not any(rebuild_from_vectors(release, sources, restored).values())
    assert paper_rows(restored) == (papers, chunks)
    assert (
        A[2]
        in _ok(
            litkit(restored, "search-passages", "lunar rhythms", "--mode", "exact", "--json")
        ).stdout
    )
    monkeypatch.setattr(articles, "load_model", lambda *_: FakeEmbedder())
    records = {"710": pubmed_xml(*A).encode(), "PMC811": FULL.encode()}
    for mode in ("semantic", "hybrid"):
        result = search_vectors(
            release,
            "lunar rhythms",
            limit=4,
            cache=tmp_path / "cache",
            fetch=records.__getitem__,
            mode=mode,
        )
        assert not result["unavailable"] and {p["pmid"] for p in result["passages"]} == {
            "710",
            "711",
        }


def test_bulk_checkpoint_rechecks_same_size_reordered_and_missing_records(tmp_path, monkeypatch):
    archive = tmp_path / "records.tar"
    write_tar(archive, {"bulk.xml": bulk(A, B).decode()})
    build = Build(tmp_path / "producer", archive)
    build.run()
    updated = ("710", A[1], "An abstract about solar cycles.")
    write_tar(archive, {"bulk.xml": bulk(B, updated, ("712", "Third", "Third abstract.")).decode()})
    build.run()
    assert build.run()[2:] == (0, 0)
    with closing(sqlite3.connect(build.db)) as db:
        assert db.execute("SELECT pmid,abstract FROM papers ORDER BY pmid").fetchall() == [
            ("710", updated[2]),
            ("711", B[2]),
            ("712", "Third abstract."),
        ]
        assert db.execute(
            "SELECT count(*) FROM files WHERE content_sha256 IS NOT NULL"
        ).fetchone() == (3,)


@pytest.mark.parametrize("pubmed_shard", [0, 1])
def test_independent_producers_keep_abstract_only_papers_and_oa_bodies(tmp_path, pubmed_shard):
    from litkit.db.schema import init_db
    from litkit.db.sharding import merge_shard_databases

    abstract = tmp_path / "records.xml.gz"
    abstract.write_bytes(gzip.compress(bulk(A, B)))
    full = write_tar(tmp_path / "full.tar", {"full.xml": FULL})
    for shard, archive in ((pubmed_shard, abstract), (1 - pubmed_shard, full)):
        producer = Build(tmp_path, archive, shard_id=shard)
        producer.run()
    with closing(init_db(tmp_path / "litkit.sqlite3")) as db:
        merge_shard_databases(db, segment_dir=producer.segments)
        assert db.execute("SELECT pmid,text_source FROM papers ORDER BY pmid").fetchall() == [
            ("710", "pubmed"),
            ("711", "jats-full-text"),
        ]
        assert db.execute(
            "SELECT count(*) FROM chunks WHERE text LIKE '%distinctive full body%'"
        ).fetchone() == (1,)
