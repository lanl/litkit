"""CPU rebuild, source drift and on-demand retrieval from a portable release."""

import json
import sqlite3
from contextlib import closing

import faiss
import pytest

from conftest import write_tar
from litkit.portable.record import file_hash
from litkit.portable.release import export_vectors
from test_portable_vectors import MODELS, licensed_article, portable_source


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
            release, "coffee", limit=5, cache=tmp_path / code, fetch=lambda _: response.encode()
        )
        assert all("Replacement" not in hit["text"] for hit in result["passages"])
        assert result["unavailable"] and len(result["passages"]) == (1 if code == "by" else 0)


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
