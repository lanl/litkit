"""CPU rebuild, source drift and on-demand retrieval from a portable release."""

import sqlite3
from contextlib import closing

import faiss
import pytest
import test_portable_vectors
from test_portable_vectors import MODELS, licensed_article

from conftest import write_tar
from litkit.portable.record import file_hash
from litkit.portable.release import export_vectors

portable_source = test_portable_vectors.portable_source


def test_cpu_restore_preserves_queried_passages_and_vector_files(
    tmp_path, portable_source, monkeypatch
):
    from shutil import copytree

    from conftest import FakeEmbedder
    from litkit.portable import articles
    from litkit.portable.restore import rebuild_from_vectors
    from litkit.retrieval.progressive import search_passages

    workspace, sources = portable_source
    release, restored = tmp_path / "release", tmp_path / "remote" / "workspace"
    export_vectors(workspace, release, settings=MODELS)
    relocated = copytree(sources, tmp_path / "remote" / "archives")
    monkeypatch.setattr(
        articles, "load_model", lambda *_: pytest.fail("a matching rebuild loaded a model")
    )
    report = rebuild_from_vectors(release, relocated, restored)
    assert not any(report.values())
    for kind in ("papers", "chunks"):
        assert file_hash(restored / "indices" / f"{kind}.faiss") == file_hash(
            workspace / "indices" / f"{kind}.faiss"
        )

    def queries(ws):
        embedder = FakeEmbedder()
        return [
            search_passages(
                q,
                mode=mode,
                db_path=ws / "sqlite/litkit.sqlite3",
                paper_index_path=ws / "indices/papers.faiss",
                chunk_index_path=ws / "indices/chunks.faiss",
                paper_embedder=embedder,
                chunk_embedder=embedder,
            )
            for q in ("black coffee", "navigation")
            for mode in ("exact", "semantic", "hybrid")
        ]

    assert queries(restored) == queries(workspace)


def test_restore_selectively_reembeds_and_removes_withdrawn_ids(
    tmp_path, portable_source, monkeypatch
):
    from conftest import FakeEmbedder
    from litkit.portable import articles
    from litkit.portable.restore import rebuild_from_vectors

    workspace, sources = portable_source
    release = tmp_path / "release"
    export_vectors(workspace, release, settings=MODELS)
    changed_body = "The revised passage concerns roasting beans."
    write_tar(
        sources / "papers.tar",
        {
            "renamed.xml": licensed_article("PMC31", "Black coffee", "by", changed_body),
            "two.xml": licensed_article(
                "PMC99", "Mayflies", "by-nc", "The new paper concerns mayflies."
            ),
        },
    )
    models = {k: FakeEmbedder() for k in ("papers", "chunks")}
    monkeypatch.setattr(articles, "load_model", lambda k, mode, model: models[k])
    restored = tmp_path / "restored"
    report = rebuild_from_vectors(release, sources, restored)
    assert report["changed_sources"] == ["papers.tar"]
    assert len(report["changed_chunks"]) == 1 and len(report["new_chunks"]) == 2
    assert len(report["missing_papers"]) == len(report["new_papers"]) == 1
    assert len(report["missing_chunks"]) == 2 and not report["changed_papers"]
    inputs = [t for batch in models["chunks"].calls for t in batch]
    assert (
        changed_body in inputs
        and len(inputs) == 3
        and all("Private abstract about Black coffee" not in t for t in inputs)
    )
    assert len(models["papers"].calls) == len(models["papers"].calls[0]) == 1
    with closing(sqlite3.connect(restored / "sqlite/litkit.sqlite3")) as db:
        for table in ("papers", "chunks"):
            idx = faiss.read_index(str(restored / f"indices/{table}.faiss"))
            assert sorted(faiss.vector_to_array(idx.id_map)) == [
                r[0] for r in db.execute(f"SELECT id FROM {table} ORDER BY id")
            ]
        assert {r[0] for r in db.execute("SELECT pmcid FROM papers")} == {"PMC31", "PMC99"}


@pytest.mark.parametrize("mode", ["semantic", "hybrid"])
def test_fetched_passages_are_verified_cached_and_reused_in_full_rebuild(
    tmp_path, portable_source, monkeypatch, mode
):
    from conftest import FakeEmbedder
    from litkit.portable import articles
    from litkit.portable.restore import rebuild_from_vectors
    from litkit.portable.search import search_vectors

    workspace, sources = portable_source
    release, cache = tmp_path / "release", tmp_path / "cache"
    export_vectors(workspace, release, licenses=["CC-BY-4.0"], settings=MODELS)
    monkeypatch.setattr(articles, "load_model", lambda *_: FakeEmbedder())
    calls = []

    def fetch(pmcid):
        calls.append(pmcid)
        return licensed_article(
            "PMC31", "Black coffee", "by", "Private passage espresso. " * 12
        ).encode()

    result = search_vectors(release, "espresso", mode=mode, limit=5, cache=cache, fetch=fetch)
    assert calls == ["PMC31"] and len(result["passages"]) == 2 and not result["unavailable"]
    assert (
        search_vectors(release, "espresso", mode=mode, limit=5, cache=cache, fetch=fetch) == result
    )
    assert calls == ["PMC31"]
    empty = tmp_path / "missing"
    empty.mkdir()
    # Existing caches predate the download checksums. A complete match against
    # the release's paper and passage hashes still permits an offline restore.
    next(cache.glob("*/*.sha256")).unlink()
    restored = tmp_path / "restored"
    monkeypatch.setattr(
        articles, "load_model", lambda *_: pytest.fail("a verified cached article loaded a model")
    )
    report = rebuild_from_vectors(release, empty, restored, cache=cache)
    assert (
        report["missing_sources"] == ["papers.tar"]
        and len(report["cached_papers"]) == 1
        and not report["missing_papers"]
    )
    assert file_hash(restored / "indices/chunks.faiss") == file_hash(release / "chunks.faiss")


def test_on_demand_never_returns_drifted_text_or_excluded_license(
    tmp_path, portable_source, monkeypatch
):
    from conftest import FakeEmbedder
    from litkit.portable import articles
    from litkit.portable.search import search_vectors

    workspace, _ = portable_source
    release = tmp_path / "release"
    export_vectors(workspace, release, licenses=["CC-BY-4.0"], settings=MODELS)
    monkeypatch.setattr(articles, "load_model", lambda *_: FakeEmbedder())
    for code in ("by", "by-nc"):
        response = licensed_article("PMC31", "Black coffee", code, "Replacement body.")
        result = search_vectors(
            release,
            "coffee",
            limit=5,
            cache=tmp_path / code,
            fetch=lambda _, xml=response: xml.encode(),
        )
        assert all("Replacement" not in hit["text"] for hit in result["passages"])
        assert result["unavailable"] and len(result["passages"]) == (1 if code == "by" else 0)
        if code == "by":
            assert (
                search_vectors(
                    release,
                    "coffee",
                    limit=5,
                    cache=tmp_path / code,
                    fetch=lambda _: pytest.fail("Unmodified remote drift was fetched again"),
                )
                == result
            )


def test_restore_refuses_corrupt_release_without_publishing_workspace(tmp_path, portable_source):
    from litkit.portable.restore import rebuild_from_vectors

    workspace, sources = portable_source
    release, output = tmp_path / "release", tmp_path / "output"
    export_vectors(workspace, release, settings=MODELS)
    with (release / "chunks.faiss").open("ab") as changed:
        changed.write(b"changed")
    with pytest.raises(ValueError, match="checksum"):
        rebuild_from_vectors(release, sources, output)
    assert not output.exists()


@pytest.mark.parametrize("well_formed", [False, True])
def test_corrupt_cached_xml_is_recovered_online_and_reported_offline(
    tmp_path, portable_source, monkeypatch, well_formed
):
    from conftest import FakeEmbedder
    from litkit.portable import articles
    from litkit.portable.restore import rebuild_from_vectors
    from litkit.portable.search import search_vectors

    workspace, _ = portable_source
    release, cache = tmp_path / "release", tmp_path / "cache"
    export_vectors(workspace, release, settings=MODELS)
    monkeypatch.setattr(articles, "load_model", lambda *_: FakeEmbedder())
    records = {
        "PMC31": licensed_article("PMC31", "Black coffee", "by", "Private passage espresso. " * 12),
        "PMC42": licensed_article(
            "PMC42", "Road maps", "by-nc", "Private passage navigation. " * 12
        ),
    }
    calls = []

    def fetch(identifier):
        calls.append(identifier)
        return records[identifier].encode()

    options = dict(cache=cache, limit=10, fetch=fetch)
    original = search_vectors(release, "navigation", **options)
    bad = next(cache.glob("*/*.xml"))
    bad.write_bytes(
        bad.read_bytes().replace(b"Private passage", b"Damaged passage")
        if well_formed
        else b"<article"
    )
    empty = tmp_path / "empty"
    empty.mkdir()
    result = rebuild_from_vectors(release, empty, tmp_path / "restored", cache=cache)
    assert result["invalid_cached_papers"] == [int(bad.stem)]
    assert result["missing_papers"] == [int(bad.stem)] and len(result["cached_papers"]) == 1
    assert search_vectors(release, "navigation", **options) == original
    assert len(calls) == 3 and bad.stat().st_size > 20


def test_restore_uses_verified_surviving_alias(tmp_path, monkeypatch):
    from test_build_and_query import _ok, litkit

    from litkit.portable import articles
    from litkit.portable.restore import rebuild_from_vectors

    sources, workspace = tmp_path / "sources", tmp_path / "ws"
    sources.mkdir()
    record = licensed_article("PMC31", "Same", "by", "Identical surviving passage.")
    for name in ("early", "latest"):
        write_tar(sources / (name + ".tar"), {name + ".xml": record})
    _ok(
        litkit(
            workspace,
            "--build-only",
            "--faiss-writer",
            "--tar-dir",
            str(sources),
            "--chunks-index",
            "flat",
        )
    )
    release = tmp_path / "release"
    export_vectors(workspace, release, settings=MODELS)
    (sources / "latest.tar").unlink()
    monkeypatch.setattr(
        articles, "load_model", lambda *_: pytest.fail("verified alias was embedded")
    )
    report = rebuild_from_vectors(release, sources, tmp_path / "restored")
    assert report["missing_sources"] == ["latest.tar"] and not report["missing_papers"]


@pytest.mark.parametrize("metadata_only", [False, True])
def test_repeated_member_name_restores_the_published_edition(tmp_path, monkeypatch, metadata_only):
    from test_build_and_query import _ok, litkit

    from litkit.portable import articles
    from litkit.portable.restore import rebuild_from_vectors

    sources, workspace = tmp_path / "sources", tmp_path / "original"
    sources.mkdir()
    title = "Published study"
    first_title = title if metadata_only else "Earlier report"
    first = licensed_article("PMC31", first_title, "by", "An observation.")
    last = licensed_article("PMC31", title, "by-nc", "An observation.")
    write_tar(sources / "papers.tar", [("same.xml", first), ("same.xml", last)])
    _ok(
        litkit(
            workspace,
            "--build-only",
            "--faiss-writer",
            "--tar-dir",
            str(sources),
            "--papers-index",
            "flat",
            "--chunks-index",
            "flat",
        )
    )
    release, restored = tmp_path / "release", tmp_path / "restored"
    export_vectors(workspace, release, settings=MODELS)
    monkeypatch.setattr(
        articles, "load_model", lambda *_: pytest.fail("Matching archive needed embeddings")
    )
    assert not any(rebuild_from_vectors(release, sources, restored).values())
    for ws in (workspace, restored):
        with closing(sqlite3.connect(ws / "sqlite/litkit.sqlite3")) as db:
            assert db.execute("SELECT title,license FROM papers").fetchall() == [
                (title, "CC-BY-NC-4.0")
            ]


def test_on_demand_tries_other_identifier_after_valid_but_changed_xml(tmp_path, monkeypatch):
    from test_build_and_query import _ok, litkit

    from conftest import FakeEmbedder, jats, pubmed_xml
    from litkit.portable import articles
    from litkit.portable.restore import rebuild_from_vectors
    from litkit.portable.search import search_vectors

    sources, workspace = tmp_path / "sources", tmp_path / "original"
    sources.mkdir()
    # A JATS abstract-only record can also be reproduced from its PubMed citation.
    title, abstract = "A current title", "Time series in cells."
    original = jats(pmid="718", pmcid="PMC31", title=title, abstract=abstract)
    write_tar(sources / "papers.tar", {"one.xml": original})
    _ok(
        litkit(
            workspace,
            "--build-only",
            "--faiss-writer",
            "--tar-dir",
            str(sources),
            "--papers-index",
            "flat",
            "--chunks-index",
            "flat",
        )
    )
    release = tmp_path / "release"
    export_vectors(workspace, release, settings=MODELS)
    monkeypatch.setattr(articles, "load_model", lambda *_: FakeEmbedder())
    called = []

    def fetch(identifier):
        called.append(identifier)
        if identifier == "PMC31":
            return original.replace(title, "A different title").encode()
        return pubmed_xml("718", title, abstract).encode()

    options = dict(cache=tmp_path / "cache", fetch=fetch)
    hits = search_vectors(release, "cells", **options)
    assert {h["text"] for h in hits["passages"]} == {abstract, f"{title} {abstract}"}
    assert not hits["unavailable"] and called == ["PMC31", "718"]
    assert search_vectors(release, "cells", **options) == hits and len(called) == 2
    empty = tmp_path / "empty"
    empty.mkdir()
    restored = tmp_path / "restored"
    monkeypatch.setattr(
        articles, "load_model", lambda *_: pytest.fail("complete alternate XML loaded a model")
    )
    report = rebuild_from_vectors(release, empty, restored, cache=options["cache"])
    assert report["cached_papers"] == [1] and not report["missing_papers"]
    assert file_hash(release / "chunks.faiss") == file_hash(restored / "indices/chunks.faiss")


@pytest.mark.parametrize("change_archive", [False, True])
@pytest.mark.parametrize("later_revision", [False, True])
def test_archive_keeps_only_the_published_owner_of_a_repeated_member(
    tmp_path, monkeypatch, change_archive, later_revision
):
    from test_build_and_query import _ok, litkit

    from conftest import jats
    from litkit.portable import articles
    from litkit.portable.restore import rebuild_from_vectors

    sources, workspace = tmp_path / "sources", tmp_path / "original"
    sources.mkdir()
    editions = [
        jats(pmcid=i, title=t, paragraphs=[body])
        for i, t, body in (
            ("PMC41", "older", "source one"),
            ("PMC42", "newer", "revised second source" if later_revision else "source two"),
        )
    ]
    write_tar(sources / "papers.tar", [("same.xml", edition) for edition in editions])
    _ok(
        litkit(
            workspace,
            "--build-only",
            "--faiss-writer",
            "--tar-dir",
            str(sources),
            "--papers-index",
            "flat",
            "--chunks-index",
            "flat",
        )
    )
    release, restored = tmp_path / "release", tmp_path / "restored"
    export_vectors(workspace, release, settings=MODELS)
    if change_archive:
        write_tar(
            sources / "papers.tar",
            [("same.xml", edition) for edition in editions] + [("notes.txt", "extra")],
        )
    monkeypatch.setattr(
        articles, "load_model", lambda *_: pytest.fail("unchanged TAR loaded an embedder")
    )
    report = rebuild_from_vectors(release, sources, restored)
    assert report.pop("changed_sources") == (["papers.tar"] if change_archive else [])
    assert not any(report.values())
    for table, fields in (
        ("papers", "id,doc_id,pmcid,title"),
        ("chunks", "id,paper_id,ord,text"),
        ("files", "path,size,mtime,paper_id"),
    ):
        with (
            closing(sqlite3.connect(workspace / "sqlite/litkit.sqlite3")) as original,
            closing(sqlite3.connect(restored / "sqlite/litkit.sqlite3")) as rebuilt,
        ):
            assert original.execute(f"SELECT {fields} FROM {table} ORDER BY 1").fetchall() == (
                rebuilt.execute(f"SELECT {fields} FROM {table} ORDER BY 1").fetchall()
            )
    for kind in ("papers", "chunks"):
        assert file_hash(release / f"{kind}.faiss") == file_hash(restored / f"indices/{kind}.faiss")


def test_on_demand_combines_verified_hits_from_both_records_and_caches_each(tmp_path, monkeypatch):
    from test_build_and_query import _ok, litkit

    from conftest import FakeEmbedder, jats, pubmed_xml
    from litkit.portable import articles
    from litkit.portable.search import search_vectors

    sources, workspace = tmp_path / "sources", tmp_path / "workspace"
    sources.mkdir()
    title, abstract = "Mineral catalog", "Zeolite crystalline basalt."
    body = [(word + " ") * 215 for word in ("zucchini", "copper", "amber", "saffron")]
    published = jats(pmcid="PMC31", pmid="718", title=title, abstract=abstract, paragraphs=body)
    write_tar(sources / "a.tar", {"entry.xml": published})
    _ok(
        litkit(
            workspace,
            "--build-only",
            "--faiss-writer",
            "--tar-dir",
            str(sources),
            "--papers-index",
            "flat",
            "--chunks-index",
            "flat",
        )
    )
    release = tmp_path / "release"
    export_vectors(workspace, release, settings=MODELS)
    monkeypatch.setattr(articles, "load_model", lambda *_: FakeEmbedder())
    pmc = published.replace(abstract, "A revised abstract.").replace(
        "</article-meta>",
        '<permissions><license xlink:href="https://creativecommons.org/licenses/by-nc/4.0/"/>'
        '</permissions><related-article related-article-type="retraction-forward"/></article-meta>',
    )
    calls = []

    def fetch(identifier):
        calls.append(identifier)
        return (pmc if identifier == "PMC31" else pubmed_xml("718", title, abstract)).encode()

    options = dict(cache=tmp_path / "cache", fetch=fetch)
    # A body-only request can be answered from PMC alone. Its cached, revised
    # abstract must not mask the PubMed version on the next request.
    assert search_vectors(release, body[0], limit=1, **options)["passages"]
    assert calls == ["PMC31"]
    query = f"{title} {abstract}"
    single = search_vectors(release, query, limit=1, **options)
    assert not single["unavailable"] and [p["text"] for p in single["passages"]] == [query]
    assert calls == ["PMC31", "718"]

    result = search_vectors(release, query, limit=20, **options)
    assert not result["unavailable"]
    assert {p["ord"] for p in result["passages"]} == {-1, 0, 1, 2, 3}
    for hit in result["passages"]:
        if hit["ord"] == -1:
            assert (
                hit["source_identifier"] == "718"
                and not hit["retracted"]
                and hit["license"] is None
            )
        else:
            assert (
                hit["source_identifier"] == "PMC31"
                and hit["retracted"]
                and hit["license"] == "CC-BY-NC-4.0"
            )
    assert search_vectors(release, query, limit=20, **options) == result
    assert calls == ["PMC31", "718"]


@pytest.mark.parametrize(
    ("licenses", "older_catalog"), [([], False), (["CC-BY-4.0"], False), ([], True)]
)
def test_two_published_papers_keep_editions_at_the_same_member(
    tmp_path, monkeypatch, licenses, older_catalog
):
    import json

    from test_build_and_query import _ok, litkit

    from conftest import FakeEmbedder
    from litkit.portable import articles
    from litkit.portable.restore import rebuild_from_vectors
    from litkit.portable.search import search_vectors

    sources, workspace = tmp_path / "sources", tmp_path / "original"
    sources.mkdir()

    def xml(identifier, title, license_code):
        return licensed_article(
            identifier, title, license_code, ("Findings from " + title + ". ") * 50
        )

    first = xml("PMC111", "Second edition A", "by")
    second = xml("PMC222", "Third edition of B here", "by-nc")
    write_tar(
        sources / "old.tar",
        {"a.xml": xml("PMC111", "Old A", "by"), "b.xml": xml("PMC222", "Old B", "by-nc")},
    )
    _ok(
        litkit(
            workspace,
            "--build-only",
            "--faiss-writer",
            "--tar-dir",
            str(sources),
            "--papers-index",
            "flat",
            "--chunks-index",
            "flat",
        )
    )
    write_tar(sources / "revisions.tar", [("same.xml", first), ("same.xml", second)])
    _ok(
        litkit(
            workspace,
            "--build-only",
            "--faiss-writer",
            "--tar-dir",
            str(sources),
            "--papers-index",
            "flat",
            "--chunks-index",
            "flat",
            "--chunk-target-chars",
            "500",
        )
    )
    with closing(sqlite3.connect(workspace / "sqlite/litkit.sqlite3")) as db:
        if older_catalog:
            db.execute("UPDATE papers SET publication_source=NULL")
            db.commit()
        published = db.execute(
            "SELECT id,pmcid,title,build_member FROM papers ORDER BY id"
        ).fetchall()
        assert len(published) == 2 and published[0][3] == published[1][3]
        assert db.execute(
            "SELECT paper_id FROM files WHERE path=?", (published[0][3],)
        ).fetchone() == (published[1][0],)
    expected = published[:1] if licenses else published
    release, restored = tmp_path / "release", tmp_path / "restored"
    manifest = export_vectors(workspace, release, licenses=licenses, settings=MODELS)
    if older_catalog:
        with closing(sqlite3.connect(release / "mapping.sqlite3")) as mapping:
            mapping.execute("DROP TABLE shared_editions")
            mapping.commit()
        manifest["checksums"]["mapping.sqlite3"] = file_hash(release / "mapping.sqlite3")
        (release / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    assert {s["name"] for s in manifest["sources"]} == {"old.tar", "revisions.tar"}
    monkeypatch.setattr(
        articles, "load_model", lambda *_: pytest.fail("unchanged members loaded a model")
    )
    assert not any(rebuild_from_vectors(release, sources, restored).values())
    for kind in ("papers", "chunks"):
        assert file_hash(release / f"{kind}.faiss") == file_hash(restored / f"indices/{kind}.faiss")
    with closing(sqlite3.connect(restored / "sqlite/litkit.sqlite3")) as db:
        assert (
            db.execute("SELECT id,pmcid,title,build_member FROM papers ORDER BY id").fetchall()
            == expected
        )
        assert db.execute(
            "SELECT paper_id FROM files WHERE path=?", (published[0][3],)
        ).fetchone() == (expected[-1][0],)
    write_tar(
        sources / "revisions.tar", [("same.xml", first), ("same.xml", second), ("note.txt", "new")]
    )
    drifted = tmp_path / "drifted"
    drift = rebuild_from_vectors(release, sources, drifted)
    assert drift.pop("changed_sources") == ["revisions.tar"] and not any(drift.values())
    monkeypatch.setattr(articles, "load_model", lambda *_: FakeEmbedder())
    options = dict(
        cache=tmp_path / "cache",
        limit=20,
        fetch=lambda i: (first if i == "PMC111" else second).encode(),
    )
    hits = search_vectors(release, "findings", **options)
    assert not hits["unavailable"] and {h["pmcid"] for h in hits["passages"]} == {
        r[1] for r in expected
    }
    empty = tmp_path / "empty"
    empty.mkdir()
    recovered = tmp_path / "from-cache"
    report = rebuild_from_vectors(release, empty, recovered, cache=options["cache"])
    assert sorted(report["cached_papers"]) == [r[0] for r in expected]
    assert file_hash(release / "chunks.faiss") == file_hash(recovered / "indices/chunks.faiss")
    exported_again = export_vectors(recovered, tmp_path / "from-cache-release", settings=MODELS)
    assert [source["name"] for source in exported_again["sources"]] == ["revisions.tar"]


def test_pmids_without_pmc_full_text_can_be_fetched_and_cached(tmp_path, monkeypatch):
    from test_build_and_query import _ok, litkit

    from conftest import FakeEmbedder, pubmed_xml
    from litkit.portable import articles
    from litkit.portable.restore import rebuild_from_vectors
    from litkit.portable.search import search_vectors

    sources, workspace = tmp_path / "sources", tmp_path / "ws"
    sources.mkdir()
    abstract = pubmed_xml("710", "Abstract-only paper", "A distinct result about tidal clocks.")
    write_tar(sources / "pubmed.tar", {"entry.xml": abstract})
    _ok(
        litkit(
            workspace,
            "--build-only",
            "--faiss-writer",
            "--tar-dir",
            str(sources),
            "--stage1-mode",
            "none",
            "--chunks-index",
            "flat",
        )
    )
    release, cache = tmp_path / "release", tmp_path / "cache"
    export_vectors(workspace, release, settings={"chunk_model": MODELS["chunk_model"]})
    calls = []

    def fetch(identifier):
        calls.append(identifier)
        return abstract.encode()

    monkeypatch.setattr(articles, "load_model", lambda *_: FakeEmbedder())
    options = dict(cache=cache, limit=2, fetch=fetch)
    result = search_vectors(release, "tidal clocks", **options)
    assert result["passages"] and not result["unavailable"]
    assert {p["pmid"] for p in result["passages"]} == {"710"}
    assert all("tidal clocks" in p["text"] and not p["pmcid"] for p in result["passages"])
    assert search_vectors(release, "tidal clocks", **options) == result and calls == ["710"]
    (sources / "pubmed.tar").unlink()
    restored = tmp_path / "restored"
    report = rebuild_from_vectors(release, sources, restored, cache=cache)
    assert len(report["cached_papers"]) == 1 and not report["missing_papers"]
    assert not (restored / "indices/papers.faiss").exists()


def test_fetched_text_reports_its_current_license_and_retraction(
    tmp_path, portable_source, monkeypatch
):
    from conftest import FakeEmbedder
    from litkit.portable import articles
    from litkit.portable.search import search_vectors

    workspace, _ = portable_source
    release = tmp_path / "release"
    export_vectors(workspace, release, settings=MODELS)
    monkeypatch.setattr(articles, "load_model", lambda *_: FakeEmbedder())
    record = licensed_article("PMC31", "Black coffee", "by-nc", "Private passage espresso. " * 12)
    record = record.replace(
        "</article-meta>",
        '<related-article related-article-type="retraction-forward"/></article-meta>',
    )
    result = search_vectors(
        release, "espresso", limit=4, cache=tmp_path / "cache", fetch=lambda _: record.encode()
    )
    assert result["passages"] and all(
        p["license"] == "CC-BY-NC-4.0" and p["retracted"] for p in result["passages"]
    )
    assert all("/by-nc/" in p["license_url"] for p in result["passages"])


def test_restore_rejects_incorrect_index_dimensions(tmp_path, portable_source):
    import json

    from litkit.portable.restore import rebuild_from_vectors

    workspace, sources = portable_source
    release, restored = tmp_path / "release", tmp_path / "restored"
    export_vectors(workspace, release, settings=MODELS)
    path = release / "manifest.json"
    manifest = json.loads(path.read_bytes())
    manifest["indices"]["chunks"]["dimension"] += 1
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="metadata disagrees"):
        rebuild_from_vectors(release, sources, restored)
    assert not restored.exists()


def test_cached_search_validates_changed_index_metadata_before_returning_empty(
    tmp_path, portable_source
):
    import json

    from litkit.portable.search import search_vectors, verified_manifest

    workspace, _ = portable_source
    release, cache = tmp_path / "release", tmp_path / "cache"
    manifest = export_vectors(workspace, release, settings=MODELS)
    verified_manifest(release, cache)
    manifest["indices"]["chunks"]["count"] = 0
    (release / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="metadata disagrees with chunks.faiss"):
        search_vectors(release, "sample", cache=cache)
