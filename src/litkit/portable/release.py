"""Export a text-free catalog and matching FAISS files from a completed workspace."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import sqlite3
import tempfile
from contextlib import closing, contextmanager
from pathlib import Path

import faiss
import numpy as np

from litkit.concurrent.locking import LockManager
from litkit.config.paths import WorkspacePaths
from litkit.db.handoff import readable_database
from litkit.db.publication import read_publication
from litkit.db.schema import get_stage1_mode, table_columns
from litkit.index.ids import copy_hnsw_without_ids, make_id_selector, safe_remove_ids
from litkit.index.introspection import kind_and_core
from litkit.portable.record import file_hash

FORMAT_VERSION = 1
PAPER_FIELDS = (
    "doc_id",
    "pmid",
    "pmcid",
    "doi",
    "title",
    "year",
    "authors",
    "journal",
    "source_path",
    "license",
    "license_url",
    "article_type",
    "publication_types",
    "retracted",
)
CATALOG = """
CREATE TABLE articles(id INTEGER PRIMARY KEY, doc_id TEXT UNIQUE NOT NULL, metadata TEXT NOT NULL,
                      digest TEXT NOT NULL, current_file TEXT);
CREATE TABLE passages(id INTEGER PRIMARY KEY, paper_id INTEGER NOT NULL, ord INTEGER NOT NULL,
                      digest TEXT NOT NULL, UNIQUE(paper_id,ord));
CREATE TABLE files(source TEXT NOT NULL, member TEXT NOT NULL, paper_id INTEGER NOT NULL,
                   original TEXT NOT NULL, PRIMARY KEY(source, member));
CREATE INDEX files_paper ON files(paper_id);
"""


def digest(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@contextmanager
def new_directory(destination):
    """Publish only a completed release or workspace. A failed attempt can be retried."""
    destination = Path(destination).resolve()
    if destination.exists():
        raise FileExistsError(f"Choose a new output directory: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".litkit-", dir=destination.parent) as temporary:
        stage = Path(temporary) / "output"
        stage.mkdir()
        yield stage
        stage.rename(destination)


def archive_member(uri):
    archive, separator, member = uri.removeprefix("tar://").rpartition("!/")
    if not uri.startswith("tar://") or not separator or not member:
        raise ValueError(f"Cannot identify the source archive for {uri!r}")
    return archive, member


def safe_path(root, relative):
    path = (Path(root) / relative).resolve()
    if Path(relative).is_absolute() or not path.is_relative_to(Path(root).resolve()):
        raise ValueError(f"Invalid release path {relative!r}")
    return path


def remove_labels(index, ids):
    if not len(ids):
        return
    if kind_and_core(index)[0] == "hnsw":
        copy_hnsw_without_ids(faiss.clone_index(index), index, set(map(int, ids)))
    else:
        safe_remove_ids(index, make_id_selector(ids))


def export_index(db, catalog, kind, source, target):
    """Check the entire label mapping before publishing even a filtered subset."""
    index = faiss.read_index(str(source))
    if not isinstance(index, faiss.IndexIDMap2):
        raise ValueError(f"{kind} index has no external ID map")
    mapping = "articles" if kind == "papers" else "passages"
    catalog.execute("DROP TABLE IF EXISTS temp.labels")
    catalog.execute("CREATE TEMP TABLE labels(id INTEGER PRIMARY KEY)")
    labels = faiss.rev_swig_ptr(index.id_map.data(), index.ntotal) if index.ntotal else []
    try:
        catalog.executemany("INSERT INTO labels VALUES (?)", ((int(i),) for i in labels))
    except sqlite3.IntegrityError as error:
        raise ValueError(
            f"Duplicate {kind} vectors. Reconcile the workspace before export."
        ) from error
    row_count = db.execute(f"SELECT count(*) FROM {kind}").fetchone()[0]
    if (
        row_count != index.ntotal
        or db.execute(f"SELECT 1 FROM {kind} WHERE in_index IS NOT 1 LIMIT 1").fetchone()
    ):
        raise ValueError(f"Incomplete {kind} index. Reconcile the workspace before export.")
    if any(
        a != b
        for a, b in zip(
            db.execute(f"SELECT id FROM {kind} ORDER BY id"),
            catalog.execute("SELECT id FROM labels ORDER BY id"),
            strict=True,
        )
    ):
        raise ValueError(f"{kind} vector IDs differ from workspace rows. Reconcile before export.")
    if catalog.execute(f"SELECT id FROM {mapping} EXCEPT SELECT id FROM labels LIMIT 1").fetchone():
        raise ValueError(f"Missing {kind} vector ID")
    excluded = np.fromiter(
        (r[0] for r in catalog.execute(f"SELECT id FROM labels EXCEPT SELECT id FROM {mapping}")),
        dtype=np.int64,
    )
    if len(excluded):
        remove_labels(index, excluded)
        if index.ntotal != row_count - len(excluded):
            raise ValueError(f"Could not remove all excluded {kind} vectors")
        faiss.write_index(index, str(target))
    else:
        shutil.copyfile(source, target)
    return {"kind": kind_and_core(index)[0], "dimension": index.d, "count": index.ntotal}


def export_vectors(workspace, output, *, licenses=(), settings=None, source_root=None):
    paths = WorkspacePaths.from_env_or_default(workspace_override=Path(workspace))
    locks = LockManager.from_paths(paths)
    with (
        new_directory(output) as stage,
        locks.db_lock(),
        locks.faiss_lock(),
        readable_database(paths.db_path) as db,
    ):
        db.execute("BEGIN")
        if read_publication(db):
            raise ValueError("Finish the interrupted build before exporting its vectors.")
        catalog_path = stage / "mapping.sqlite3"
        with (
            closing(sqlite3.connect(catalog_path)) as catalog,
            (stage / "attribution.jsonl").open("w", encoding="utf-8") as attribution,
        ):
            catalog.executescript(CATALOG)
            cols = table_columns(db, "papers")
            fields = [f"p.{k}" if k in cols else "NULL" for k in PAPER_FIELDS]
            embedding = "p.embedding_text" if "embedding_text" in cols else "NULL"
            member = "p.build_member" if "build_member" in cols else "NULL"
            source_paths = {}
            source_names = [
                r[0]
                for r in db.execute(
                    "SELECT DISTINCT substr(path,7,instr(path,'!/')-7) FROM files WHERE path LIKE 'tar://%'"
                )
            ]
            common = (
                Path(os.path.commonpath([str(Path(p).parent) for p in source_names]))
                if source_names
                else Path(".")
            )
            for original in source_names:
                source_paths[original] = Path(original).relative_to(common).as_posix()
            allowed = set(licenses)
            for row in db.execute(
                f"""SELECT p.id,{','.join(fields)}, {member},
                COALESCE({embedding}, (SELECT text FROM chunks WHERE paper_id=p.id AND ord=-1 ORDER BY id DESC LIMIT 1),
                trim(coalesce(title,'') || ' ' || coalesce(abstract,''))) FROM papers p ORDER BY p.id"""
            ):
                pid = row[0]
                metadata = dict(zip(PAPER_FIELDS, row[1:-2], strict=True))
                if allowed and (metadata.get("license") or "unknown") not in allowed:
                    continue
                if not metadata["doc_id"]:
                    raise ValueError(f"Paper {pid} has no stable doc_id")
                catalog.execute(
                    "INSERT INTO articles VALUES (?,?,?,?,?)",
                    (
                        pid,
                        metadata["doc_id"],
                        json.dumps(metadata),
                        digest(row[-1] or "untitled"),
                        row[-2],
                    ),
                )
                attribution.write(
                    json.dumps(
                        {
                            k: metadata[k]
                            for k in (
                                "doc_id",
                                "pmid",
                                "pmcid",
                                "doi",
                                "title",
                                "authors",
                                "year",
                                "journal",
                                "license",
                                "license_url",
                            )
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
            # Read passages in index order per selected paper, bounding memory by a single row.
            for (pid,) in catalog.execute("SELECT id FROM articles"):
                catalog.executemany(
                    "INSERT INTO passages VALUES (?,?,?,?)",
                    (
                        (cid, pid, ordinal, digest(text))
                        for cid, ordinal, text in db.execute(
                            "SELECT id,ord,text FROM chunks WHERE paper_id=?", (pid,)
                        )
                    ),
                )
            for path, pid in db.execute("SELECT path,paper_id FROM files"):
                original, member_name = archive_member(path)
                catalog.execute(
                    "INSERT INTO files SELECT ?,?,?,? WHERE EXISTS(SELECT 1 FROM articles WHERE id=?)",
                    (source_paths[original], member_name, pid, path, pid),
                )
            if catalog.execute(
                "SELECT id FROM articles EXCEPT SELECT paper_id FROM files LIMIT 1"
            ).fetchone():
                raise ValueError("A selected paper lacks an archive member mapping")
            manifest = {
                "format": FORMAT_VERSION,
                "stage1_mode": get_stage1_mode(db),
                "licenses": list(licenses),
                "sources": [],
                "indices": {},
                "checksums": {},
            }
            records = {}
            if db.execute("SELECT 1 FROM sqlite_master WHERE name='build_sources'").fetchone():
                for path, sha, size, options in db.execute("SELECT * FROM build_sources"):
                    records.setdefault(path, []).append((sha, size, json.loads(options)))
            for original, name in source_paths.items():
                options = records.get(original, [])
                if len(options) > 1:
                    raise ValueError(
                        f"Multiple source versions or build configurations recorded for {name}. Rebuild from the intended archive."
                    )
                if options:
                    sha, size, config = options[0]
                    config = complete_settings(config, settings or {})
                else:
                    path = safe_path(source_root, name) if source_root else Path(original)
                    if not settings or not path.is_file():
                        raise ValueError(
                            f"Legacy source {name} needs its archive and explicit build settings"
                        )
                    config, sha, size = settings, file_hash(path), path.stat().st_size
                validate_settings(config, manifest["stage1_mode"])
                manifest["sources"].append(dict(name=name, sha256=sha, size=size, settings=config))
            for kind, path in (
                ("papers", paths.paper_index_path),
                ("chunks", paths.chunk_index_path),
            ):
                if kind == "papers" and manifest["stage1_mode"] == "none":
                    continue
                name = f"{kind}.faiss"
                manifest["indices"][kind] = export_index(db, catalog, kind, path, stage / name)
            catalog.commit()
        for name in (
            "mapping.sqlite3",
            "attribution.jsonl",
            *(f"{k}.faiss" for k in manifest["indices"]),
        ):
            manifest["checksums"][name] = file_hash(stage / name)
        (stage / "manifest.json").write_text(
            json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
        )
    return manifest


def complete_settings(recorded, supplied):
    """Fill missing legacy provenance without relabeling known vectors."""
    result = dict(recorded)
    for key, value in supplied.items():
        existing = result.get(key)
        if isinstance(existing, dict) and isinstance(value, dict):
            value = complete_settings(existing, value)
        elif existing is not None and existing != value:
            raise ValueError(f"Supplied setting disagrees with the build record for {key}")
        result[key] = value
    return result


def validate_settings(settings, mode):
    required = {
        "litkit_version",
        "chunk_target_chars",
        "chunk_min_chars",
        "chunk_overlap",
        "include_tables",
        "max_table_chars",
        "paper_model",
        "chunk_model",
    }
    if missing := required.difference(settings):
        raise ValueError(f"Missing build settings: {sorted(missing)}")
    for key in (("chunk_model",) if mode == "none" else ("paper_model", "chunk_model")):
        model = settings[key]
        if not model or not model.get("name") or not model.get("revision"):
            raise ValueError(f"Supply the model name and revision for {key} in the build settings")


def read_manifest(release, *, verify=True):
    release = Path(release)
    data = json.loads((release / "manifest.json").read_text(encoding="utf-8"))
    if data["format"] != FORMAT_VERSION or data["stage1_mode"] not in {"specter2", "mpnet", "none"}:
        raise ValueError("Unsupported vector release format or Stage-1 mode")
    required = {"mapping.sqlite3", "attribution.jsonl", "chunks.faiss"}
    if data["stage1_mode"] != "none":
        required.add("papers.faiss")
    if set(data["checksums"]) != required:
        raise ValueError("Incomplete vector release checksums")
    for item in data["sources"]:
        safe_path(release, item["name"])
        validate_settings(item["settings"], data["stage1_mode"])
    if verify:
        for name in required:
            if file_hash(release / name) != data["checksums"][name]:
                raise ValueError(f"Release checksum mismatch for {name}")
    return data
