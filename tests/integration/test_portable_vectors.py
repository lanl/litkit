"""Portable FAISS releases preserve external IDs across machines and source revisions."""

import hashlib
import json
import sqlite3
import tarfile
from contextlib import closing

import faiss
import pytest
from test_build_and_query import _ok, litkit

from conftest import downgrade_to_0_3_33, jats, write_tar
from litkit.index.io import faiss_load
from litkit.portable.record import file_hash
from litkit.portable.release import archive_names, export_vectors, read_manifest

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
    sources = tmp_path / "papers.tar!"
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
    bundle = tmp_path / "文献 release"
    manifest = export_vectors(workspace, bundle, licenses=licenses, settings=MODELS)
    assert [s["name"] for s in manifest["sources"]] == ["papers.tar"]
    assert manifest["sources"][0]["sha256"] == file_hash(sources / "papers.tar")
    assert manifest["sources"][0]["settings"]["chunk_model"] == MODELS["chunk_model"]
    assert b"Private passage" not in (bundle / "mapping.sqlite3").read_bytes()
    assert b"Private abstract" not in (bundle / "mapping.sqlite3").read_bytes()
    with closing(sqlite3.connect(bundle / "mapping.sqlite3")) as mapping:
        for table, kind in (("articles", "papers"), ("passages", "chunks")):
            ids = [r[0] for r in mapping.execute(f"SELECT id FROM {table} ORDER BY id")]
            index = faiss_load(bundle / f"{kind}.faiss")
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


def test_export_uses_only_selected_sources_and_reads_ali_license(tmp_path):
    sources = tmp_path / "sources!"
    sources.mkdir()
    workspace = tmp_path / "workspace"
    url = "https://creativecommons.org/licenses/by/4.0/"
    license_xml = (
        '<permissions><license><ali:license_ref xmlns:ali="http://www.niso.org/schemas/ali/1.0/">'
        f" {url} </ali:license_ref></license></permissions>"
    )
    xml = jats(pmcid="PMC33", title="Included").replace(
        "</article-meta>", license_xml + "</article-meta>"
    )
    member = "supplement!/one.xml"
    write_tar(sources / "one.tar", {member: xml})
    excluded = write_tar(
        sources / "two.tar", {"two.xml": licensed_article("PMC44", "Excluded", "by-nc", "Text.")}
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
    with closing(sqlite3.connect(workspace / "sqlite" / "litkit.sqlite3")) as db:
        db.execute("DELETE FROM build_sources WHERE path=?", (str(excluded),))
        db.commit()
    excluded.unlink()
    settings = tmp_path / "settings.json"
    settings.write_text(json.dumps(MODELS))
    bundle = tmp_path / "文献 release"
    proc = _ok(
        litkit(
            workspace,
            "export-vectors",
            str(bundle),
            "--settings",
            str(settings),
            "--license",
            "CC-BY-4.0",
        )
    )
    assert [s["name"] for s in json.loads(proc.stdout)["sources"]] == ["one.tar"]
    entry = json.loads((bundle / "attribution.jsonl").read_text())
    assert (entry["pmcid"], entry["license"], entry["license_url"]) == ("PMC33", "CC-BY-4.0", url)
    with closing(sqlite3.connect(bundle / "mapping.sqlite3")) as db:
        assert db.execute("SELECT source,member FROM files").fetchall() == [("one.tar", member)]


def test_mixed_recorded_and_relocated_legacy_sources(tmp_path, portable_source):
    workspace, sources = portable_source
    legacy = write_tar(sources / "legacy.tar", {"three.xml": jats(pmcid="PMC55", title="Third")})
    _ok(
        litkit(
            workspace,
            "--build-only",
            "--faiss-writer",
            "--tar-dir",
            str(sources),
            "--chunk-target-chars",
            "500",
            "--chunks-index",
            "flat",
            "--papers-index",
            "hnsw",
        )
    )
    db_path = workspace / "sqlite" / "litkit.sqlite3"
    with closing(sqlite3.connect(db_path)) as db:
        config = json.loads(
            db.execute(
                "SELECT settings FROM build_sources WHERE path=?", (str(legacy),)
            ).fetchone()[0]
        )
        db.execute("DELETE FROM build_sources WHERE path=?", (str(legacy),))
        db.commit()
    relocated = tmp_path / "relocated"
    sources.rename(relocated)
    settings = tmp_path / "settings.json"
    settings.write_text(json.dumps({"defaults": MODELS, "sources": {legacy.name: config | MODELS}}))
    proc = _ok(
        litkit(
            workspace,
            "export-vectors",
            str(tmp_path / "release"),
            "--source-root",
            str(relocated),
            "--settings",
            str(settings),
        )
    )
    entries = {s["name"]: s for s in json.loads(proc.stdout)["sources"]}
    assert entries["legacy.tar"]["settings"]["chunk_target_chars"] == 500
    assert entries["legacy.tar"]["sha256"] == file_hash(relocated / "legacy.tar")
    assert entries["papers.tar"]["settings"]["chunk_target_chars"] == 1200
    different_model = config | MODELS | {"chunk_model": {"name": "fixture", "revision": "v2"}}
    with pytest.raises(ValueError, match="chunk_model differs.*Rebuild"):
        export_vectors(
            workspace,
            tmp_path / "mixed-model",
            source_root=relocated,
            settings={"defaults": MODELS, "sources": {legacy.name: different_model}},
        )


def test_legacy_export_preserves_first_member_id_without_upgrading_workspace(
    tmp_path, portable_source
):
    workspace, _ = portable_source
    db_path = workspace / "sqlite" / "litkit.sqlite3"
    with closing(sqlite3.connect(db_path)) as db:
        config = json.loads(db.execute("SELECT settings FROM build_sources").fetchone()[0]) | MODELS
        ids = db.execute("SELECT id,doc_id FROM papers ORDER BY id").fetchall()
    downgrade_to_0_3_33(workspace)
    with closing(sqlite3.connect(db_path)) as db:
        for table in ("papers", "chunks"):
            db.execute(f"ALTER TABLE {table} DROP COLUMN in_index")
        db.commit()
    before = file_hash(db_path)
    bundle = tmp_path / "文献 release"
    export_vectors(workspace, bundle, licenses=["unknown"], settings=config)
    with closing(sqlite3.connect(bundle / "mapping.sqlite3")) as mapping:
        assert mapping.execute("SELECT id,doc_id FROM articles ORDER BY id").fetchall() == ids
    assert file_hash(db_path) == before


def test_export_validates_copied_faiss_before_publishing(tmp_path, portable_source, monkeypatch):
    from litkit.portable import release

    workspace, _ = portable_source
    copyfile = release.shutil.copyfile

    def changed_file(source, target):
        copyfile(source, target)
        if target.name == "papers.faiss":
            # Simulate a different generation of the source being copied.
            index = faiss.read_index(str(target))
            index.reset()
            faiss.write_index(index, str(target))

    monkeypatch.setattr(release.shutil, "copyfile", changed_file)
    output = tmp_path / "release"
    with pytest.raises(ValueError, match="Incomplete papers index"):
        export_vectors(workspace, output, settings=MODELS)
    assert not output.exists()


def test_archive_names_use_publisher_path_syntax():
    a, b = r"C:\PMC\a\papers.tar", r"C:\PMC\b\papers.tar"
    assert archive_names([a, b]) == {a: "a/papers.tar", b: "b/papers.tar"}
    c = r"D:\PMC\a\papers.tar"
    assert archive_names([a, c]) == {a: "C/PMC/a/papers.tar", c: "D/PMC/a/papers.tar"}


@pytest.mark.parametrize("recorded", [True, False])
def test_export_restores_mixed_windows_archive_spellings(
    tmp_path, portable_source, monkeypatch, recorded
):
    from litkit.ingest.publication_types import publication_source
    from litkit.portable import articles
    from litkit.portable.restore import rebuild_from_vectors

    workspace, sources = portable_source
    original = r"R:\publisher\papers.tar"
    with (
        closing(sqlite3.connect(workspace / "sqlite/litkit.sqlite3")) as db,
        tarfile.open(sources / "papers.tar") as tar,
    ):
        settings = (
            json.loads(db.execute("SELECT settings FROM build_sources").fetchone()[0]) | MODELS
        )
        if recorded:
            db.execute("UPDATE build_sources SET path=?", (original,))
            alternate = original.replace("\\", "/")
            db.execute(
                "INSERT INTO build_sources SELECT ?,sha256,size,settings FROM build_sources",
                (alternate,),
            )
        else:
            db.execute("DROP TABLE build_sources")
        for path, pid in db.execute("SELECT path,paper_id FROM files").fetchall():
            member = path.rsplit("!/", 1)[1]
            uri = f"tar://{original}!/{member}"
            with tar.extractfile(member) as stream:
                sha = hashlib.file_digest(stream, "sha256").digest()
            db.execute(
                "UPDATE papers SET build_member=?,publication_source=?,retracted=1 WHERE id=?",
                (uri, publication_source(uri, sha), pid),
            )
            db.execute("UPDATE files SET path=? WHERE path=?", (uri.replace("\\", "/"), path))
            if member == "one.xml":
                db.execute("INSERT INTO files(path,paper_id) VALUES(?,?)", (uri, pid))
        db.commit()
    release, restored = tmp_path / "release", tmp_path / "restored"
    manifest = export_vectors(workspace, release, settings=settings, source_root=sources)
    assert [s["name"] for s in manifest["sources"]] == ["papers.tar"]
    with closing(sqlite3.connect(release / "mapping.sqlite3")) as db:
        assert db.execute("SELECT COUNT(*) FROM shared_editions").fetchone() == (0,)
        assert db.execute(
            "SELECT COUNT(*) FROM files f JOIN articles a ON a.id=f.paper_id AND a.current_file=f.original"
        ).fetchone() == (2,)
    monkeypatch.setattr(
        articles, "load_model", lambda *_: pytest.fail("unchanged editions were re-embedded")
    )
    assert not any(rebuild_from_vectors(release, sources, restored).values())
    with closing(sqlite3.connect(restored / "sqlite/litkit.sqlite3")) as db:
        assert db.execute("SELECT retracted FROM papers ORDER BY id").fetchall() == [(1,), (1,)]


@pytest.fixture
def relocated_legacy_archives(tmp_path):
    workspace = tmp_path / "workspace"
    old = tmp_path / "old"
    nested = old / "outer.tar!" / "branch" / "a.tar"
    peer = old / "peer" / "b.tar"
    nested.parent.mkdir(parents=True)
    peer.parent.mkdir()
    write_tar(nested, {"one.xml": licensed_article("PMC1", "Coffee", "by", "Fresh beans.")})
    write_tar(peer, {"two.xml": licensed_article("PMC2", "Tea", "by-nc", "Tea leaves.")})
    manifest = tmp_path / "archives.txt"
    manifest.write_text(f"{nested}\n{peer}\n", encoding="utf-8")
    _ok(
        litkit(
            workspace,
            "--build-only",
            "--faiss-writer",
            "--tar-manifest",
            str(manifest),
            "--papers-index",
            "flat",
            "--chunks-index",
            "flat",
        )
    )
    with closing(sqlite3.connect(workspace / "sqlite/litkit.sqlite3")) as db:
        settings = json.loads(
            db.execute("SELECT settings FROM build_sources LIMIT 1").fetchone()[0]
        )
        db.execute("DROP TABLE build_sources")
        if "\\" in str(old):
            # Emulate a POSIX publisher's paths when the receiver runs on Windows.
            for (path,) in db.execute("SELECT path FROM files").fetchall():
                db.execute("UPDATE files SET path=? WHERE path=?", (path.replace("\\", "/"), path))
        db.commit()
    relocated = old.rename(tmp_path / "newroot")
    return workspace, relocated, settings | MODELS


@pytest.mark.parametrize("licenses", [[], ["CC-BY-4.0"], ["CC-BY-NC-4.0"]])
def test_relocated_nested_legacy_archive_uses_its_member(
    tmp_path, relocated_legacy_archives, licenses
):
    workspace, relocated, settings = relocated_legacy_archives
    nested, peer = "outer.tar!/branch/a.tar", "peer/b.tar"
    expected = {nested: "one.xml", peer: "two.xml"}
    if licenses:
        excluded = nested if licenses == ["CC-BY-NC-4.0"] else peer
        (relocated / excluded).unlink()
        del expected[excluded]
    release = tmp_path / "release"
    manifest = export_vectors(
        workspace, release, settings=settings, licenses=licenses, source_root=relocated
    )
    assert {s["name"]: s["sha256"] for s in manifest["sources"]} == {
        name: file_hash(relocated / name) for name in expected
    }
    with closing(sqlite3.connect(release / "mapping.sqlite3")) as mapping:
        assert dict(mapping.execute("SELECT source,member FROM files")) == expected


def test_ambiguous_relocated_legacy_archive_is_diagnosed(tmp_path, relocated_legacy_archives):
    workspace, relocated, settings = relocated_legacy_archives
    write_tar(
        relocated / "outer.tar",
        {"branch/a.tar!/one.xml": licensed_article("PMC1", "Coffee", "by", "Fresh beans.")},
    )
    settings_file = tmp_path / "settings.json"
    settings_file.write_text(json.dumps(settings))
    release = tmp_path / "release"
    result = litkit(
        workspace,
        "export-vectors",
        str(release),
        "--settings",
        str(settings_file),
        "--source-root",
        str(relocated),
    )
    assert result.returncode != 0
    assert "Cannot identify a unique source archive" in result.stderr
    assert "one.xml" in result.stderr
    assert not release.exists()
    # Neither possible interpretation of the excluded article is needed.
    filtered = export_vectors(
        workspace, release, licenses=["CC-BY-NC-4.0"], settings=settings, source_root=relocated
    )
    assert [archive["name"] for archive in filtered["sources"]] == ["peer/b.tar"]


@pytest.mark.parametrize("replace_recorded", [False, True])
def test_recorded_archive_prefix_does_not_own_a_nested_legacy_member(
    tmp_path, relocated_legacy_archives, replace_recorded
):
    from litkit.portable.record import SOURCE_SCHEMA

    workspace, relocated, settings = relocated_legacy_archives
    unrelated = write_tar(relocated / "outer.tar", {"other.xml": jats(title="Other article")})
    with closing(sqlite3.connect(workspace / "sqlite/litkit.sqlite3")) as db:
        db.execute(SOURCE_SCHEMA)
        db.execute(
            "INSERT INTO build_sources VALUES(?,?,?,?)",
            (
                (tmp_path / "old/outer.tar").as_posix(),
                file_hash(unrelated),
                unrelated.stat().st_size,
                json.dumps(settings),
            ),
        )
        db.commit()
    name = "outer.tar!/branch/a.tar"
    release = tmp_path / "release"
    if replace_recorded:
        write_tar(unrelated, {"other.xml": jats(title="A later archive version")})
        with pytest.raises(ValueError, match="supply the recorded edition"):
            export_vectors(
                workspace, release, settings=settings, licenses=["CC-BY-4.0"], source_root=relocated
            )
        assert not release.exists()
        return
    manifest = export_vectors(
        workspace, release, settings=settings, licenses=["CC-BY-4.0"], source_root=relocated
    )
    assert [(s["name"], s["sha256"]) for s in manifest["sources"]] == [
        (name, file_hash(relocated / name))
    ]
    with closing(sqlite3.connect(release / "mapping.sqlite3")) as mapping:
        assert mapping.execute("SELECT source,member FROM files").fetchall() == [(name, "one.xml")]


@pytest.mark.parametrize("duplicate_member", [False, True])
def test_relocated_legacy_archive_with_an_unrelated_basename(tmp_path, duplicate_member):
    workspace, old = tmp_path / "workspace", tmp_path / "old"
    year = old / "2025"
    year.mkdir(parents=True)
    xml = jats(pmcid="PMC123", title="Selected paper")
    write_tar(year / "papers.tar", {"selected.xml": xml})
    _ok(
        litkit(
            workspace,
            "--build-only",
            "--faiss-writer",
            "--tar-dir",
            str(year),
            "--papers-index",
            "flat",
            "--chunks-index",
            "flat",
        )
    )
    with closing(sqlite3.connect(workspace / "sqlite/litkit.sqlite3")) as db:
        settings = (
            json.loads(db.execute("SELECT settings FROM build_sources").fetchone()[0]) | MODELS
        )
        db.execute("DROP TABLE build_sources")
        db.commit()
    relocated = old.rename(tmp_path / "newroot")
    member = "selected.xml" if duplicate_member else "other.xml"
    write_tar(relocated / "papers.tar", {member: jats(title="Different paper")})
    release = tmp_path / "export"
    if duplicate_member:
        with pytest.raises(ValueError, match="Cannot identify a unique source archive"):
            export_vectors(workspace, release, settings=settings, source_root=relocated)
        assert not release.exists()
    else:
        manifest = export_vectors(workspace, release, settings=settings, source_root=relocated)
        assert [(s["name"], s["sha256"]) for s in manifest["sources"]] == [
            ("2025/papers.tar", file_hash(relocated / "2025/papers.tar"))
        ]
        with closing(sqlite3.connect(release / "mapping.sqlite3")) as mapping:
            assert mapping.execute("SELECT source,member FROM files").fetchall() == [
                ("2025/papers.tar", "selected.xml")
            ]


def test_release_reader_checks_manifest_before_using_files(tmp_path, portable_source):
    workspace, _ = portable_source
    bundle = tmp_path / "文献 release"
    manifest = export_vectors(workspace, bundle, settings=MODELS)
    assert read_manifest(bundle) == manifest
    entry = manifest["sources"][0]
    for changed, diagnostic in (
        ({"indices": {}}, "index metadata"),
        ({"sources": [entry, entry]}, "Duplicate source"),
        ({"sources": [entry | {"name": "../archive.tar"}]}, "Invalid release path"),
        ({"sources": [entry | {"size": -1}]}, "checksum or size"),
        (
            {"sources": [entry | {"settings": entry["settings"] | {"include_tables": "false"}}]},
            "boolean",
        ),
    ):
        (bundle / "manifest.json").write_text(json.dumps(manifest | changed))
        with pytest.raises(ValueError, match=diagnostic):
            read_manifest(bundle, verify=False)


def test_archive_names_can_be_downloaded_on_windows(tmp_path):
    from litkit.portable.release import safe_path

    with pytest.raises(ValueError, match="collide"):
        archive_names(["/data/Cohort.tar", "/data/cohort.tar"])
    for name in ("studies/CON.tar", "bad?/papers.tar", "trailing./papers.tar"):
        with pytest.raises(ValueError, match="Invalid release path"):
            safe_path(tmp_path, name)
