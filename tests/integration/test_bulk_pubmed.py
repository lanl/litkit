"""PubMed baseline records coexist with OA full text in actual builds and releases."""

import gzip
import hashlib
import shutil
import sqlite3
from contextlib import closing
from itertools import permutations

import faiss
import numpy as np
import pytest
from lxml import etree
from test_batch_resume import Build
from test_build_and_query import _ok, litkit
from test_portable_vectors import MODELS

from conftest import FakeEmbedder, jats, pubmed_xml, write_tar
from litkit.build.ingest_loop import iter_tar_articles
from litkit.portable import articles
from litkit.portable.release import LegacyArchives, archive_candidates, export_vectors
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


@pytest.mark.parametrize(
    "filename,count", [("records.xml.gz", 2), ("records.tar", 2), ("records.tar", 1)]
)
def test_relocated_archive_can_resolve_a_logical_pubmed_member(tmp_path, filename, count):
    nested = tmp_path / "outer.tar!" / filename
    nested.parent.mkdir()
    data = bulk(*(A, B)[:count])
    if filename.endswith(".gz"):
        nested.write_bytes(gzip.compress(data))
    else:
        write_tar(nested, {"records.xml": data.decode()})
    # A receiver may have both a similarly named tar and the moved distribution.
    write_tar(tmp_path / "outer.tar", {"other.xml": FULL})
    uri = f"tar:///published/outer.tar!/{filename}!/records.xml#pmid={A[0]}"
    with closing(sqlite3.connect(":memory:")) as db:
        archives = LegacyArchives(tmp_path, {}, db)
        assert archives.member(uri, archive_candidates(uri, {})) == (
            f"/published/outer.tar!/{filename}",
            f"records.xml#pmid={A[0]}",
        )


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
    _ok(
        litkit(
            restored,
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
    records = etree.fromstring(bulk(A, B))
    references = etree.SubElement(etree.SubElement(records[1], "PubmedData"), "ArticleIdList")
    etree.SubElement(references, "ArticleId", IdType="pmc").text = "PMC811"
    abstract.write_bytes(gzip.compress(etree.tostring(records)))
    full = write_tar(
        tmp_path / "full.tar",
        {
            "full.xml": jats(
                pmid="711", title="Full text", paragraphs=["A distinctive full body passage."]
            )
        },
    )
    for shard, archive in ((pubmed_shard, abstract), (1 - pubmed_shard, full)):
        producer = Build(tmp_path, archive, shard_id=shard)
        producer.run()
    with closing(init_db(tmp_path / "litkit.sqlite3")) as db:
        merge_shard_databases(db, segment_dir=producer.segments)
        assert db.execute("SELECT pmcid FROM papers WHERE pmid='711'").fetchone() == ("PMC811",)
        assert db.execute("SELECT pmid,text_source FROM papers ORDER BY pmid").fetchall() == [
            ("710", "pubmed"),
            ("711", "jats-full-text"),
        ]
        assert db.execute(
            "SELECT count(*) FROM chunks WHERE text LIKE '%distinctive full body%'"
        ).fetchone() == (1,)


@pytest.mark.parametrize("workers", [1, 4])
def test_compound_checkpoint_cannot_skip_a_replacement_singleton(tmp_path, workers):
    archive = tmp_path / "set.tar"
    write_tar(archive, {"batch.xml": bulk(A, B).decode()})
    producer = Build(tmp_path / "producer", archive)
    producer.run(parse_workers=workers)
    third = ("713", "Replacement singleton", "A new abstract.")
    write_tar(archive, {"batch.xml": bulk(third).decode()})
    producer.run(parse_workers=workers)
    with closing(sqlite3.connect(producer.db)) as db:
        assert db.execute("SELECT abstract FROM papers WHERE pmid='713'").fetchone() == (third[2],)
    assert producer.run(parse_workers=workers)[2:] == (0, 0)


def copy_build_workspace(build, ws):
    (ws / "sqlite").mkdir(parents=True)
    (ws / "indices").mkdir()
    shutil.copyfile(build.db, ws / "sqlite/litkit.sqlite3")
    for name, index in (("papers", build.paper_path), ("chunks", build.chunk_path)):
        shutil.copyfile(index, ws / "indices" / f"{name}.faiss")


def test_repacked_legacy_pubmed_editions_sharing_one_member_keep_their_status(
    tmp_path, monkeypatch
):
    from litkit.ingest import pubmed_bulk

    sources = tmp_path / "sources"
    sources.mkdir()
    first = write_tar(sources / "old.tar", {"a.xml": bulk(A).decode(), "b.xml": bulk(B).decode()})
    build = Build(tmp_path / "build", first, producer=False)
    revised_a = (A[0], "A second edition", "An updated abstract for A.")
    revised_b = (B[0], "Revised B edition", "Different observations for B.")
    editions = [("same.xml", bulk(rec).decode()) for rec in (revised_a, revised_b)]
    revisions = write_tar(sources / "editions.tar", editions)
    with monkeypatch.context() as old_reader:
        old_reader.setattr(pubmed_bulk, "member_records", lambda m, s, **kw: [(m, s)])
        build.run()
        build.run(tar_paths=[revisions])
    ws, release, remote = (tmp_path / name for name in ("workspace", "release", "remote"))
    copy_build_workspace(build, ws)
    with closing(sqlite3.connect(ws / "sqlite/litkit.sqlite3")) as db:
        assert db.execute(
            "SELECT count(*),count(DISTINCT build_member) FROM papers"
        ).fetchone() == (2, 1)
        db.execute("UPDATE papers SET retracted=1")
        db.commit()
    export_vectors(ws, release, settings=MODELS)
    write_tar(revisions, [*editions, ("notes.txt", "Unrelated addition")])
    monkeypatch.setattr(
        articles, "load_model", lambda *_: pytest.fail("re-embedded unchanged papers")
    )
    report = rebuild_from_vectors(release, sources, remote)
    assert report["changed_sources"] == ["editions.tar"]
    assert not any(rows for key, rows in report.items() if key != "changed_sources")
    with closing(sqlite3.connect(remote / "sqlite/litkit.sqlite3")) as db:
        assert db.execute("SELECT pmid,title,retracted FROM papers ORDER BY pmid").fetchall() == [
            (rec[0], rec[1], 1) for rec in (revised_a, revised_b)
        ]


@pytest.mark.parametrize("count", [1, 2])
def test_unchanged_restore_reads_the_published_unsuffixed_pubmed_record(
    tmp_path, monkeypatch, count
):
    from litkit.ingest import pubmed_bulk
    from litkit.ingest.publication_types import publication_source

    sources = tmp_path / "sources"
    sources.mkdir()
    xml = bulk(*(A, B)[:count])
    path = write_tar(sources / "old.tar", {"set.xml": xml.decode()})
    build = Build(tmp_path / "build", path, producer=False)
    with monkeypatch.context() as old_reader:
        # Previous releases parsed the first paper from the physical PubmedArticleSet.
        old_reader.setattr(pubmed_bulk, "member_records", lambda m, s, **kw: [(m, s)])
        build.run()
    ws = tmp_path / "workspace"
    copy_build_workspace(build, ws)
    with closing(sqlite3.connect(ws / "sqlite/litkit.sqlite3")) as db:
        uri = f"tar://{path}!/set.xml"
        assert db.execute("SELECT pmid,build_member,publication_source FROM papers").fetchall() == [
            (A[0], uri, publication_source(uri, hashlib.sha256(xml).digest()))
        ]
        db.execute("UPDATE papers SET retracted=1,publication_types='[\"review\"]'")
        db.commit()
    release, remote = tmp_path / "release", tmp_path / "remote"
    export_vectors(ws, release, settings=MODELS)
    monkeypatch.setattr(
        articles, "load_model", lambda *_: pytest.fail("re-embedded legacy release")
    )
    assert not any(rebuild_from_vectors(release, sources, remote).values())
    with closing(sqlite3.connect(remote / "sqlite/litkit.sqlite3")) as db:
        assert db.execute(
            "SELECT pmid,abstract,retracted,publication_types FROM papers"
        ).fetchall() == [(A[0], A[2], 1, '["review"]')]
    for name in ("papers.faiss", "chunks.faiss"):
        assert (remote / "indices" / name).read_bytes() == (ws / "indices" / name).read_bytes()
    monkeypatch.setattr(articles, "load_model", lambda *_: FakeEmbedder())
    write_tar(path, {"notes.txt": "Unrelated change", "set.xml": xml.decode()})
    repacked = tmp_path / "repacked"
    report = rebuild_from_vectors(release, sources, repacked)
    assert report["changed_sources"] == ["old.tar"] and not report["changed_papers"]
    assert len(report["new_papers"]) == count - 1
    with closing(sqlite3.connect(repacked / "sqlite/litkit.sqlite3")) as db:
        assert db.execute(
            "SELECT retracted,publication_types FROM papers WHERE pmid=?", (A[0],)
        ).fetchone() == (1, '["review"]')
    write_tar(path, {"set.xml": xml.decode().replace(A[2], "Updated abstract.")})
    revised = tmp_path / "revised"
    rebuild_from_vectors(release, sources, revised)
    with closing(sqlite3.connect(revised / "sqlite/litkit.sqlite3")) as db:
        assert db.execute(
            "SELECT abstract,retracted FROM papers WHERE pmid=?", (A[0],)
        ).fetchone() == ("Updated abstract.", 0)


@pytest.mark.parametrize("workers", [1, 4])
def test_interrupted_bulk_distribution_restores_every_vector(tmp_path, workers):
    archive = tmp_path / "baseline.xml.gz"
    archive.write_bytes(
        gzip.compress(bulk(*[(str(i), f"Paper {i}", f"Abstract {i}.") for i in range(1, 14)]))
    )
    interrupted = Build(tmp_path / "resume", archive)
    clean = Build(tmp_path / "clean", archive)

    class InterruptOnLast(FakeEmbedder):
        def encode(self, texts, **kwargs):
            if any("Paper 13" in text for text in texts):
                raise RuntimeError("interrupted bulk build")
            return super().encode(texts, **kwargs)

    options = dict(paper_batch=1, parse_workers=workers)
    with pytest.raises(RuntimeError, match="interrupted bulk build"):
        interrupted.run(paper_embedder=InterruptOnLast(), **options)
    assert 0 < interrupted.progress() < 13
    interrupted.run(**options)
    clean.run(**options)
    for (ids, vectors), (expected_ids, expected_vectors) in zip(
        interrupted.consume(), clean.consume(), strict=True
    ):
        assert ids == expected_ids
        np.testing.assert_array_equal(vectors, expected_vectors)


def test_abstract_only_training_fills_the_requested_vector_budget(tmp_path):
    from litkit.build.training import train_ivfpq_index
    from litkit.concurrent.locking import FileLock

    path = tmp_path / "baseline.xml.gz"
    path.write_bytes(
        gzip.compress(bulk(*[(str(i), "Title", f"Abstract {i}.") for i in range(1, 101)]))
    )
    embedder = FakeEmbedder()
    train_ivfpq_index(
        chunk_dim=32,
        chunk_embedder=embedder,
        tar_dir=tmp_path,
        tar_manifest=None,
        train_samples=64,
        batch_train_flush=25,
        ivf_nlist=1,
        pq_m=4,
        nprobe=1,
        chunk_index_path=tmp_path / "chunks.faiss",
        chunk_trained_flag=tmp_path / "chunks.trained.json",
        faiss_lock_path=tmp_path / "faiss.writer.lock",
        db_lock_path=tmp_path / "db.writer.lock",
        FileLock=FileLock,
        is_faiss_writer=False,
    )
    assert sum(map(len, embedder.calls)) == 64


@pytest.mark.parametrize("pubmed_first", [False, True])
@pytest.mark.parametrize("published_abstract", [False, True])
def test_restore_selects_new_full_text_and_keeps_pubmed_identifiers(
    tmp_path, monkeypatch, pubmed_first, published_abstract
):
    sources = tmp_path / "sources"
    sources.mkdir()
    baseline = sources / ("a.xml.gz" if pubmed_first else "z.xml.gz")
    records = etree.fromstring(bulk(A, B))
    ids = etree.SubElement(etree.SubElement(records[1], "PubmedData"), "ArticleIdList")
    etree.SubElement(ids, "ArticleId", IdType="pmc").text = "PMC811"
    baseline.write_bytes(gzip.compress(etree.tostring(records) if published_abstract else bulk(A)))
    ws, release, remote = (tmp_path / name for name in ("ws", "release", "remote"))
    _ok(
        litkit(
            ws,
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
    export_vectors(ws, release, settings=MODELS)
    baseline.write_bytes(gzip.compress(etree.tostring(records)))
    full = jats(pmid=B[0], title="OA article", abstract=B[2], paragraphs=["Full body passage."])
    write_tar(sources / ("z.tar" if pubmed_first else "a.tar"), {"oa.xml": full})
    monkeypatch.setattr(articles, "load_model", lambda *_: FakeEmbedder())
    report = rebuild_from_vectors(release, sources, remote)
    assert len(report["new_papers"]) == (0 if published_abstract else 1)
    with closing(sqlite3.connect(remote / "sqlite/litkit.sqlite3")) as db:
        assert db.execute(
            "SELECT pmid,pmcid,title,text_source FROM papers ORDER BY pmid"
        ).fetchall() == [
            (A[0], "", A[1], "pubmed"),
            (B[0], "PMC811", "OA article", "jats-full-text"),
        ]
        assert db.execute(
            "SELECT c.text FROM chunks c JOIN papers p ON p.id=c.paper_id WHERE p.pmid=? AND c.text LIKE '%Full body%'",
            (B[0],),
        ).fetchall() == [("Full body passage.",)]
        assert db.execute(
            "SELECT count(*) FROM files f JOIN papers p ON p.id=f.paper_id WHERE p.pmid=?", (B[0],)
        ).fetchone() == (2,)
        for table in ("papers", "chunks"):
            index = faiss.read_index(str(remote / "indices" / f"{table}.faiss"))
            assert sorted(faiss.vector_to_array(index.id_map)) == [
                row[0] for row in db.execute(f"SELECT id FROM {table} ORDER BY id")
            ]


@pytest.mark.parametrize("pubmed_first", [False, True])
def test_filtered_restore_keeps_new_abstract_when_full_text_license_is_excluded(
    tmp_path, monkeypatch, pubmed_first
):
    sources = tmp_path / "sources"
    sources.mkdir()
    archive = sources / "corpus.tar"
    write_tar(archive, {"baseline.xml": bulk(A).decode()})
    ws, release, remote = (tmp_path / name for name in ("ws", "release", "remote"))
    _ok(
        litkit(
            ws,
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
    export_vectors(ws, release, settings=MODELS, licenses=["unknown"])
    permissions = '<permissions><license xlink:href="https://creativecommons.org/licenses/by/4.0/"/></permissions>'
    full = FULL.replace("</article-meta>", permissions + "</article-meta>")
    files = [("baseline.xml", bulk(A, B).decode()), ("oa.xml", full)]
    write_tar(archive, files if pubmed_first else files[::-1])
    monkeypatch.setattr(articles, "load_model", lambda *_: FakeEmbedder())
    report = rebuild_from_vectors(release, sources, remote)
    assert len(report["new_papers"]) == 1
    with closing(sqlite3.connect(remote / "sqlite/litkit.sqlite3")) as db:
        assert db.execute(
            "SELECT pmid,abstract,text_source FROM papers ORDER BY pmid"
        ).fetchall() == [(A[0], A[2], "pubmed"), (B[0], B[2], "pubmed")]
        assert not db.execute(
            "SELECT 1 FROM chunks WHERE text LIKE '%distinctive full body%'"
        ).fetchall()


def test_restore_retains_pubmed_abstract_when_mapped_oa_file_is_withdrawn(tmp_path, monkeypatch):
    sources = tmp_path / "sources"
    sources.mkdir()
    (sources / "abstracts.xml.gz").write_bytes(gzip.compress(bulk(A, B)))
    full = write_tar(sources / "full.tar", {"oa.xml": FULL})
    workspace = tmp_path / "ws"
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
    release = tmp_path / "release"
    export_vectors(workspace, release, settings=MODELS)
    full.unlink()
    monkeypatch.setattr(articles, "load_model", lambda *_: FakeEmbedder())
    restored = tmp_path / "restored"
    report = rebuild_from_vectors(release, sources, restored)
    assert not report["missing_papers"] and report["missing_sources"] == ["full.tar"]
    with closing(sqlite3.connect(restored / "sqlite/litkit.sqlite3")) as db:
        assert db.execute(
            "SELECT abstract,text_source FROM papers WHERE pmid='711'"
        ).fetchone() == (B[2], "pubmed")
        assert not db.execute(
            "SELECT 1 FROM chunks WHERE text LIKE '%distinctive full body%'"
        ).fetchall()


@pytest.mark.parametrize("order", list(permutations(("pubmed", "historical", "current"))))
def test_changed_oa_license_preserves_permitted_pubmed_abstract(tmp_path, monkeypatch, order):
    sources = tmp_path / "sources"
    sources.mkdir()
    paths = {
        kind: sources / (str(i) + (".xml.gz" if kind == "pubmed" else ".tar"))
        for i, kind in enumerate(order)
    }
    baseline = paths["pubmed"]
    baseline.write_bytes(gzip.compress(bulk(A, B)))
    archive = paths["current"]

    def licensed(code):
        license_xml = f'<permissions><license xlink:href="https://creativecommons.org/licenses/{code}/4.0/"/></permissions>'
        return FULL.replace("</article-meta>", license_xml + "</article-meta>")

    for kind in ("historical", "current"):
        write_tar(paths[kind], {"oa.xml": licensed("by")})
    inputs = tmp_path / "files.txt"
    inputs.write_text("".join(f"{paths[k]}\n" for k in ("pubmed", "historical", "current")))
    ws, release, remote = (tmp_path / name for name in ("ws", "release", "remote"))
    _ok(
        litkit(
            ws,
            "--build-only",
            "--faiss-writer",
            "--tar-manifest",
            str(inputs),
            "--chunks-index",
            "flat",
            "--papers-index",
            "flat",
        )
    )
    manifest = export_vectors(ws, release, settings=MODELS, licenses=["CC-BY-4.0", "unknown"])
    write_tar(archive, {"oa.xml": licensed("by-nc")})
    monkeypatch.setattr(articles, "load_model", lambda *_: FakeEmbedder())
    with closing(sqlite3.connect(release / "mapping.sqlite3")) as mapping:
        pid = mapping.execute(
            "SELECT id FROM articles WHERE json_extract(metadata,'$.pmid')=?", (B[0],)
        ).fetchone()[0]
    cache = tmp_path / "cache"
    cached = articles.cache_path(cache, manifest, pid)
    cached.parent.mkdir(parents=True)
    articles.write_cached_article(cached, licensed("by").encode())
    report = rebuild_from_vectors(release, sources, remote, cache=cache)
    assert not report["cached_papers"]
    assert report["missing_papers"] == []
    with closing(sqlite3.connect(remote / "sqlite/litkit.sqlite3")) as db:
        assert db.execute(
            "SELECT pmcid,abstract,text_source,license FROM papers WHERE pmid=?", (B[0],)
        ).fetchone() == ("PMC811", B[2], "pubmed", None)
        assert not db.execute(
            "SELECT 1 FROM chunks WHERE text LIKE '%distinctive full body%'"
        ).fetchall()
