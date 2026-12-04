"""Portable FAISS releases preserve external IDs across machines and source revisions."""

import json
import sqlite3
from contextlib import closing

import faiss
import pytest

from conftest import jats, write_tar
from litkit.portable.record import file_hash
from litkit.portable.release import export_vectors
from test_build_and_query import litkit, _ok

MODELS = {
    "paper_model": {"name": "fixture", "revision": "v1"},
    "chunk_model": {"name": "fixture", "revision": "v1"},
}


def licensed_article(pmcid, title, license_code, body):
    permissions = (
        f'<permissions><license xlink:href="https://creativecommons.org/licenses/'
        f'{license_code}/4.0/"/></permissions>'
    )
    return jats(
        pmcid=pmcid, title=title, abstract="Private abstract about " + title, paragraphs=[body]
    ).replace("</article-meta>", permissions + "</article-meta>")


@pytest.fixture
def portable_source(tmp_path):
    workspace = tmp_path / "original"
    sources = tmp_path / "sources"
    sources.mkdir()
    write_tar(
        sources / "papers.tar",
        {
            "one.xml": licensed_article(
                "PMC31", "Black coffee", "by", "Private passage espresso. " * 12
            ),
            "two.xml": licensed_article(
                "PMC42", "Road maps", "by-nc", "Private passage navigation. " * 12
            ),
        },
    )
    _ok(
        litkit(
            workspace,
            "--build-only",
            "--faiss-writer",
            "--tar-dir",
            str(sources),
            "--papers-index",
            "hnsw",
            "--chunks-index",
            "flat",
        )
    )
    return workspace, sources


@pytest.mark.parametrize("licenses", [[], ["CC-BY-4.0"]])
def test_export_copies_or_filters_vectors_and_does_not_ship_text(
    tmp_path, portable_source, licenses
):
    workspace, sources = portable_source
    bundle = tmp_path / "release"
    manifest = export_vectors(workspace, bundle, licenses=licenses, settings=MODELS)
    assert manifest["sources"][0]["sha256"] == file_hash(sources / "papers.tar")
    assert manifest["sources"][0]["settings"]["chunk_model"] == MODELS["chunk_model"]
    assert b"Private passage" not in (bundle / "mapping.sqlite3").read_bytes()
    assert b"Private abstract" not in (bundle / "mapping.sqlite3").read_bytes()
    with closing(sqlite3.connect(bundle / "mapping.sqlite3")) as mapping:
        for table, kind in (("articles", "papers"), ("passages", "chunks")):
            ids = [r[0] for r in mapping.execute(f"SELECT id FROM {table} ORDER BY id")]
            index = faiss.read_index(str(bundle / f"{kind}.faiss"))
            assert sorted(faiss.vector_to_array(index.id_map)) == ids
            if not licenses:
                assert file_hash(bundle / f"{kind}.faiss") == file_hash(
                    workspace / "indices" / f"{kind}.faiss"
                )
    entries = [json.loads(line) for line in (bundle / "attribution.jsonl").read_text().splitlines()]
    assert {e["pmcid"] for e in entries} == ({"PMC31"} if licenses else {"PMC31", "PMC42"})


def test_export_rejects_conflicting_settings(tmp_path, portable_source):
    workspace, _ = portable_source
    destination = tmp_path / "release"
    with pytest.raises(ValueError, match="chunk_target_chars"):
        export_vectors(workspace, destination, settings=MODELS | {"chunk_target_chars": 999})
    assert not destination.exists()
