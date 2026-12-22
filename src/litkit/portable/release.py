"""Export a text-free catalog and matching FAISS files from a completed workspace."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import sqlite3
import tarfile
import tempfile
from contextlib import closing, contextmanager
from functools import lru_cache
from pathlib import Path, PurePosixPath, PureWindowsPath

import faiss
import numpy as np

from litkit.concurrent.locking import LockManager
from litkit.config.paths import WorkspacePaths
from litkit.db.handoff import readable_database
from litkit.db.publication import read_publication
from litkit.db.schema import get_stage1_mode, table_columns
from litkit.index.ids import copy_hnsw_without_ids, make_id_selector, safe_remove_ids
from litkit.index.introspection import kind_and_core
from litkit.index.io import faiss_load, write_index
from litkit.portable.record import archive_checksum, archive_identity, file_hash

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
    "text_source",
    "article_type",
    "publication_types",
    "retracted",
    "publication_source",
)
CATALOG = """
CREATE TABLE articles(id INTEGER PRIMARY KEY, doc_id TEXT UNIQUE NOT NULL, metadata TEXT NOT NULL,
                      digest TEXT NOT NULL, current_file TEXT);
CREATE TABLE passages(id INTEGER PRIMARY KEY, paper_id INTEGER NOT NULL, ord INTEGER NOT NULL,
                      digest TEXT NOT NULL, UNIQUE(paper_id,ord));
CREATE TABLE files(source TEXT NOT NULL, member TEXT NOT NULL, paper_id INTEGER NOT NULL,
                   original TEXT NOT NULL, PRIMARY KEY(source, member));
CREATE INDEX files_paper ON files(paper_id);
CREATE TABLE shared_editions(paper_id INTEGER PRIMARY KEY, source TEXT NOT NULL, member TEXT NOT NULL);
CREATE INDEX shared_members ON shared_editions(source,member);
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


@lru_cache(maxsize=2048)
def publisher_archive(name):
    """Compare slash and backslash spellings of the same Windows archive."""
    path = PureWindowsPath(name)
    return path.as_posix() if path.drive else name


def archive_candidates(uri, recorded):
    if not uri.startswith("tar://"):
        return []
    path = uri.removeprefix("tar://")
    candidates = [
        (publisher_archive(path[: m.start()]), path[m.end() :])
        for m in re.finditer("!/", path)
        if m.end() < len(path)
    ]
    # A directory or an XML member may itself contain the delimiter.
    return [
        pair
        for pair in candidates
        if pair[0] in recorded
        or pair[0]
        .lower()
        .endswith((".tar", ".tar.gz", ".tgz", ".tar.bz2", ".tbz2", ".tar.xz", ".txz", ".xml.gz"))
    ]


def publisher_path(name):
    return PureWindowsPath(name) if PureWindowsPath(name).drive else PurePosixPath(name)


class LegacyArchives:
    """Locate ambiguous legacy members once per archive and hash the same edition."""

    def __init__(self, source_root, records, catalog):
        self.root = Path(source_root).resolve() if source_root is not None else None
        self.records = records
        self.catalog = catalog
        self.locations = {}
        self.members = {}
        self.resolved = {}
        self.checksums = {}

    def locations_for(self, archive):
        if archive not in self.locations:
            if self.root is None:
                local = Path(archive)
                files = [local] if local.is_file() else []
            else:
                # The receiver may have copied any enclosing publisher directory.
                # Try its suffixes without walking the receiver's directory tree.
                path = publisher_path(archive)
                parts = path.parts[1:] if path.anchor else path.parts
                if path.drive:
                    volume = path.drive.strip("\\/").replace(":", "").replace("\\", "/")
                    parts = (*PurePosixPath(volume).parts, *parts)
                files = []
                for start in range(len(parts)):
                    relative = PurePosixPath(*parts[start:]).as_posix()
                    local = self.root / relative
                    if local.is_file():
                        safe_path(self.root, relative)
                        files.append(local)
            self.locations[archive] = files
        return self.locations[archive]

    def inspect(self, path, member):
        """Index names once on disk, including for multi-archive legacy workspaces."""
        logical = path.name.lower().endswith(".xml.gz") or bool(re.search(r"#pmid=[0-9]+$", member))
        key = path, logical
        if key not in self.members:
            if not self.members:
                self.catalog.execute(
                    "CREATE TEMP TABLE archive_members (archive INTEGER, member TEXT, "
                    "PRIMARY KEY(archive, member)) WITHOUT ROWID"
                )
            number = len(self.members)
            identity = archive_identity(path)
            try:
                if logical:
                    from litkit.build.ingest_loop import iter_tar_articles
                    from litkit.ingest.pubmed_bulk import record_name

                    self.catalog.executemany(
                        "INSERT OR IGNORE INTO archive_members VALUES (?,?)",
                        (
                            (number, record_name(info, meta))
                            for info, meta in iter_tar_articles(path)
                        ),
                    )
                else:
                    with tarfile.open(path, "r|*") as handle:
                        self.catalog.executemany(
                            "INSERT OR IGNORE INTO archive_members VALUES (?,?)",
                            ((number, info.name) for info in handle if info.isfile()),
                        )
            except tarfile.TarError as error:
                raise ValueError(
                    f"Cannot inspect candidate source archive {path}: {error}"
                ) from error
            self.members[key] = number, identity
        number, identity = self.members[key]
        found = self.catalog.execute(
            "SELECT 1 FROM archive_members WHERE archive=? AND member=?", (number, member)
        ).fetchone()
        return identity, found is not None

    def member(self, uri, candidates):
        if len(candidates) == 1 and (candidates[0][0] in self.records or self.root is None):
            return candidates[0]
        matches = []
        for archive, member in candidates:
            locations = self.locations_for(archive)
            versions = self.records.get(archive, [])
            if versions and not locations and Path(archive).is_file():
                locations = [Path(archive)]
            verified_record = False
            for local in locations:
                path = local.resolve()
                identity, found = self.inspect(path, member)
                if versions:
                    if path not in self.checksums:
                        self.checksums[path] = archive_checksum(path, expected=identity)
                    if self.checksums[path] not in {(sha, size) for sha, size, _ in versions}:
                        continue
                    verified_record = True
                if found:
                    matches.append((archive, member, local, identity))
            if versions and not verified_record:
                raise ValueError(
                    f"Cannot identify a unique source archive for {uri!r}: "
                    f"supply the recorded edition of {archive!r}"
                )
        if len(matches) != 1:
            raise ValueError(f"Cannot identify a unique source archive for {uri!r}")
        archive, member, local, identity = matches[0]
        if self.resolved.setdefault(archive, (local, identity)) != (local, identity):
            raise ValueError(f"Members of {archive!r} resolve to different source archives")
        return archive, member

    def relocated_name(self, archive, name):
        if self.root is not None:
            return self.resolved[archive][0].relative_to(self.root).as_posix()
        return name

    def checksum(self, archive, local):
        expected = self.resolved[archive][1] if archive in self.resolved else None
        return archive_checksum(local, expected=expected)


def archive_names(originals, *, check_collisions=True):
    """Relativize publisher paths using their original platform's path syntax."""
    paths = {name: publisher_path(name) for name in originals}
    common = os.path.commonprefix([path.parent.parts for path in paths.values()]) if paths else ()
    result = {}
    for name, path in paths.items():
        parts = path.parts[len(common) :]
        if path.anchor and not common:
            # Different Windows volumes have no common parent directory.
            volume = path.drive.strip("\\/").replace(":", "").replace("\\", "/")
            parts = (volume, *parts[1:])
        result[name] = PurePosixPath(*parts).as_posix()
    if check_collisions:
        validate_archive_names(result.values())
    return result


def validate_archive_names(names):
    names = list(names)
    if len({name.casefold() for name in names}) != len(names):
        raise ValueError("Source archive names collide after conversion to portable paths")


def safe_path(root, relative):
    if (
        not isinstance(relative, str)
        or not relative
        or str(PurePosixPath(relative)) != relative
        or relative == "."
        or "\\" in relative
        or PureWindowsPath(relative).drive
        or ".." in PurePosixPath(relative).parts
        or any(
            PureWindowsPath(part).is_reserved()
            or part.endswith((" ", "."))
            or re.search(r'[<>:"|?*\x00-\x1f]', part)
            for part in PurePosixPath(relative).parts
        )
    ):
        raise ValueError(f"Invalid release path {relative!r}")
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


def check_index_metadata(index, descriptor, name):
    actual = {"kind": kind_and_core(index)[0], "dimension": index.d, "count": index.ntotal}
    if (
        actual != descriptor
        or not isinstance(index, faiss.IndexIDMap2)
        or index.id_map.size() != index.ntotal
    ):
        raise ValueError(f"Release index metadata disagrees with {name}")


def export_index(db, catalog, kind, source, target, *, filtered):
    """Check the entire label mapping before publishing even a filtered subset."""
    mapping = "articles" if kind == "papers" else "passages"
    row_count = db.execute(f"SELECT count(*) FROM {kind}").fetchone()[0]
    selected = catalog.execute(f"SELECT count(*) FROM {mapping}").fetchone()[0]
    if not filtered and selected != row_count:
        raise ValueError(
            f"Some {kind} rows have no matching paper. Reconcile the workspace before export."
        )
    if selected == row_count:
        shutil.copyfile(source, target)
    index = faiss_load(target if selected == row_count else source)
    if not isinstance(index, faiss.IndexIDMap2):
        raise ValueError(f"{kind} index has no external ID map")
    if index.id_map.size() != index.ntotal:
        raise ValueError(f"Incomplete {kind} vector ID map. Reconcile the workspace before export.")
    catalog.execute("DROP TABLE IF EXISTS temp.labels")
    catalog.execute("CREATE TEMP TABLE labels(id INTEGER PRIMARY KEY)")
    labels = faiss.rev_swig_ptr(index.id_map.data(), index.ntotal) if index.ntotal else []
    try:
        catalog.executemany("INSERT INTO labels VALUES (?)", ((int(i),) for i in labels))
    except sqlite3.IntegrityError as error:
        raise ValueError(
            f"Duplicate {kind} vectors. Reconcile the workspace before export."
        ) from error
    if row_count != index.ntotal or (
        "in_index" in table_columns(db, kind)
        and db.execute(f"SELECT 1 FROM {kind} WHERE in_index IS NOT 1 LIMIT 1").fetchone()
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
    # Mapping IDs were selected from the same SQLite snapshot that matched all labels above.
    if selected != row_count:
        excluded = np.fromiter(
            (
                r[0]
                for r in catalog.execute(f"SELECT id FROM labels EXCEPT SELECT id FROM {mapping}")
            ),
            dtype=np.int64,
        )
        remove_labels(index, excluded)
        if index.ntotal != selected:
            raise ValueError(f"Could not remove all excluded {kind} vectors")
        write_index(index, target)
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
            fields = {k: f"p.{k}" if k in cols else "NULL" for k in PAPER_FIELDS}
            if "publication_source" in cols:
                fields["publication_source"] = (
                    "CASE WHEN p.publication_source IS NOT NULL THEN lower(hex(p.publication_source)) END"
                )
            if "doc_id" not in cols:
                # Match the stable identifier assigned by the pre-0.3.34 migration.
                db.execute(
                    """CREATE TEMP TABLE first_files AS SELECT paper_id,path FROM files
                              WHERE rowid IN (SELECT MIN(rowid) FROM files GROUP BY paper_id)"""
                )
                db.execute("CREATE UNIQUE INDEX first_files_id ON first_files(paper_id)")
                fields["doc_id"] = "(SELECT path FROM first_files WHERE paper_id=p.id)"
            embedding = "p.embedding_text" if "embedding_text" in cols else "NULL"
            member = "p.build_member" if "build_member" in cols else "NULL"
            records = {}
            if db.execute("SELECT 1 FROM sqlite_master WHERE name='build_sources'").fetchone():
                for path, sha, size, options in db.execute("SELECT * FROM build_sources"):
                    versions = records.setdefault(publisher_archive(path), [])
                    version = sha, size, json.loads(options)
                    if version not in versions:
                        versions.append(version)
            allowed = tuple(licenses)
            predicate = "1"
            if allowed:
                placeholders = ",".join("?" for _ in allowed)
                predicate = (
                    f"coalesce(nullif({fields['license']},''),'unknown') IN ({placeholders})"
                )
            where = " WHERE " + predicate if allowed else ""
            legacy = LegacyArchives(source_root, records, catalog)
            excluded_candidates, selected_sources = set(), set()
            for uri, selected in db.execute(
                f"SELECT f.path,{predicate} FROM files f JOIN papers p ON p.id=f.paper_id", allowed
            ):
                candidates = archive_candidates(uri, records)
                if selected:
                    archive, _ = legacy.member(uri, candidates)
                    selected_sources.add(archive)
                else:
                    # Preserve the publisher's directory layout without requiring
                    # access to archives excluded by the license filter.
                    excluded_candidates.add(frozenset(archive for archive, _ in candidates))
            # files.path has one owner, even when several papers were published
            # from distinct occurrences of the same tar member name.
            if "build_member" in cols:
                for pid, uri in db.execute(
                    f"""SELECT p.id,p.build_member FROM papers p LEFT JOIN files f ON f.path=p.build_member
                        WHERE p.build_member IS NOT NULL AND f.paper_id IS NOT p.id AND {predicate}""",
                    allowed,
                ):
                    archive, member_name = legacy.member(uri, archive_candidates(uri, records))
                    selected_sources.add(archive)
                    catalog.execute(
                        "INSERT INTO shared_editions VALUES (?,?,?)", (pid, archive, member_name)
                    )
            originals = set()
            for candidates in excluded_candidates:
                # An excluded member may be another paper in the same known archive.
                # A speculative delimiter split must not widen the publisher root.
                originals.update(
                    candidates & selected_sources or candidates & records.keys() or candidates
                )
            source_paths = archive_names(originals | selected_sources, check_collisions=False)
            for archive in selected_sources - records.keys():
                source_paths[archive] = legacy.relocated_name(archive, source_paths[archive])
            validate_archive_names(source_paths[archive] for archive in selected_sources)
            for pid, archive in catalog.execute(
                "SELECT paper_id,source FROM shared_editions ORDER BY paper_id"
            ):
                catalog.execute(
                    "UPDATE shared_editions SET source=? WHERE paper_id=?",
                    (source_paths[archive], pid),
                )
            defaults, by_source = supplied_settings(settings, source_paths.values())
            for row in db.execute(
                f"""SELECT p.id,{','.join(fields.values())}, {member},
                COALESCE({embedding}, (SELECT text FROM chunks WHERE paper_id=p.id AND ord=-1 ORDER BY id DESC LIMIT 1),
                trim(coalesce(title,'') || ' ' || coalesce(abstract,''))) FROM papers p {where} ORDER BY p.id""",
                allowed,
            ):
                pid = row[0]
                metadata = dict(zip(PAPER_FIELDS, row[1:-2], strict=True))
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
            catalog.executemany(
                "INSERT INTO passages VALUES (?,?,?,?)",
                (
                    (cid, pid, ordinal, digest(text))
                    for cid, pid, ordinal, text in db.execute(
                        "SELECT c.id,c.paper_id,c.ord,c.text FROM chunks c JOIN papers p ON p.id=c.paper_id"
                        + where,
                        allowed,
                    )
                ),
            )
            for path, pid, current in db.execute(
                f"SELECT f.path,f.paper_id,{member} FROM files f JOIN papers p ON p.id=f.paper_id"
                + where,
                allowed,
            ):
                original, member_name = legacy.member(path, archive_candidates(path, records))
                registered = catalog.execute(
                    """INSERT INTO files VALUES (?,?,?,?) ON CONFLICT(source,member) DO UPDATE
                       SET original=CASE WHEN excluded.original=? THEN excluded.original ELSE files.original END
                       WHERE files.paper_id=excluded.paper_id""",
                    (source_paths[original], member_name, pid, path, current),
                )
                if not registered.rowcount:
                    raise ValueError(f"Conflicting file owners for {original}!/{member_name}")
            # A different separator spelling can make a paper appear to share its
            # current member with another owner. Preserve the URI bound to its
            # publication fingerprint when the resolved file belongs to that paper.
            catalog.execute(
                """UPDATE files SET original=a.current_file
                   FROM shared_editions e JOIN articles a ON a.id=e.paper_id
                   WHERE (files.source,files.member,files.paper_id)=(e.source,e.member,e.paper_id)"""
            )
            catalog.execute(
                """DELETE FROM shared_editions AS e WHERE EXISTS
                   (SELECT 1 FROM files f WHERE
                    (f.source,f.member,f.paper_id)=(e.source,e.member,e.paper_id))"""
            )
            if catalog.execute(
                "SELECT id FROM articles EXCEPT SELECT paper_id FROM files "
                "EXCEPT SELECT paper_id FROM shared_editions LIMIT 1"
            ).fetchone():
                raise ValueError("A selected paper lacks an archive member mapping")
            manifest = {
                "format": FORMAT_VERSION,
                "stage1_mode": get_stage1_mode(db),
                "licenses": list(allowed),
                "sources": [],
                "indices": {},
                "checksums": {},
            }
            for original in sorted(selected_sources, key=source_paths.__getitem__):
                name = source_paths[original]
                supplied = defaults | by_source.get(name, {})
                options = records.get(original, [])
                if len(options) > 1:
                    raise ValueError(
                        f"Multiple source versions or build configurations recorded for {name}. Rebuild from the intended archive."
                    )
                if options:
                    sha, size, config = options[0]
                    config = complete_settings(config, supplied)
                else:
                    path = safe_path(source_root, name) if source_root else Path(original)
                    if not supplied or not path.is_file():
                        raise ValueError(
                            f"Legacy source {name} needs its archive and explicit build settings"
                        )
                    sha, size = legacy.checksum(original, path)
                    config = supplied
                validate_settings(config, manifest["stage1_mode"])
                manifest["sources"].append(dict(name=name, sha256=sha, size=size, settings=config))
            validate_models(manifest["sources"], manifest["stage1_mode"])
            for kind, path in (
                ("papers", paths.paper_index_path),
                ("chunks", paths.chunk_index_path),
            ):
                if kind == "papers" and manifest["stage1_mode"] == "none":
                    continue
                name = f"{kind}.faiss"
                manifest["indices"][kind] = export_index(
                    db, catalog, kind, path, stage / name, filtered=bool(allowed)
                )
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
        read_manifest(stage, verify=False)
    return manifest


def supplied_settings(settings, names):
    if settings is None:
        return {}, {}
    if not isinstance(settings, dict):
        raise ValueError("Build settings must be a JSON object")
    if not {"defaults", "sources"}.intersection(settings):
        return settings, {}
    if settings.keys() - {"defaults", "sources"}:
        raise ValueError("Place shared build settings under 'defaults' when using 'sources'")
    defaults = settings.get("defaults", {})
    sources = settings.get("sources", {})
    if not isinstance(defaults, dict) or not isinstance(sources, dict):
        raise ValueError("Build settings defaults and sources must be JSON objects")
    if unknown := sources.keys() - set(names):
        raise ValueError(f"Unknown source names in build settings: {sorted(unknown)}")
    if any(not isinstance(value, dict) for value in sources.values()):
        raise ValueError("Each source's settings must be a JSON object")
    return defaults, sources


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
    if not isinstance(settings, dict):
        raise ValueError("Build settings must be a JSON object")
    if missing := required.difference(settings):
        raise ValueError(f"Missing build settings: {sorted(missing)}")
    if not isinstance(settings["litkit_version"], str) or not settings["litkit_version"].strip():
        raise ValueError("Supply the LitKit version in the build settings")
    if not isinstance(settings["include_tables"], bool):
        raise ValueError("include_tables must be a boolean")
    if not isinstance(settings.get("include_figures", False), bool):
        raise ValueError("include_figures must be a boolean")
    if settings.get("include_figures") or "max_figure_chars" in settings:
        limit = settings.get("max_figure_chars")
        if type(limit) is not int or limit <= 0:
            raise ValueError("max_figure_chars must be a positive integer")
    for key in ("chunk_target_chars", "chunk_min_chars", "chunk_overlap", "max_table_chars"):
        if type(settings[key]) is not int:
            raise ValueError(f"{key} must be an integer")
    for key in (("chunk_model",) if mode == "none" else ("paper_model", "chunk_model")):
        model = settings[key]
        if not isinstance(model, dict) or not all(
            isinstance(model.get(k), str) and model[k].strip() for k in ("name", "revision")
        ):
            raise ValueError(f"Supply the model name and revision for {key} in the build settings")


def validate_models(sources, mode):
    if len(sources) < 2:
        return
    for key in (("chunk_model",) if mode == "none" else ("paper_model", "chunk_model")):
        first = sources[0]
        reference = first["settings"][key]
        for source in sources[1:]:
            model = source["settings"][key]
            if (model["name"], model["revision"]) != (reference["name"], reference["revision"]):
                raise ValueError(
                    f"{key} differs between {first['name']} ({reference['name']}@{reference['revision']}) "
                    f"and {source['name']} ({model['name']}@{model['revision']}). "
                    "Rebuild the index with one model revision."
                )


def read_manifest(release, *, verify=True):
    release = Path(release)
    data = json.loads((release / "manifest.json").read_text(encoding="utf-8"))
    if (
        not isinstance(data, dict)
        or type(data.get("format")) is not int
        or data["format"] != FORMAT_VERSION
        or data.get("stage1_mode") not in ("specter2", "mpnet", "none")
    ):
        raise ValueError("Unsupported vector release format or Stage-1 mode")
    if not isinstance(data.get("licenses"), list) or not all(
        isinstance(x, str) for x in data["licenses"]
    ):
        raise ValueError("Invalid release license filter")
    indices = {"chunks"} if data["stage1_mode"] == "none" else {"papers", "chunks"}
    if not isinstance(data.get("indices"), dict) or data["indices"].keys() != indices:
        raise ValueError("Incomplete vector release index metadata")
    for name, index in data["indices"].items():
        if (
            not isinstance(index, dict)
            or not isinstance(index.get("kind"), str)
            or not index["kind"]
            or type(index.get("dimension")) is not int
            or index["dimension"] <= 0
            or type(index.get("count")) is not int
            or index["count"] < 0
        ):
            raise ValueError(f"Invalid {name} index metadata")
    required = {"mapping.sqlite3", "attribution.jsonl", *(f"{kind}.faiss" for kind in indices)}
    if not isinstance(data.get("checksums"), dict) or data["checksums"].keys() != required:
        raise ValueError("Incomplete vector release checksums")
    if not all(
        isinstance(x, str) and re.fullmatch(r"[0-9a-f]{64}", x) for x in data["checksums"].values()
    ):
        raise ValueError("Invalid vector release checksum")
    if not isinstance(data.get("sources"), list):
        raise ValueError("Invalid source archive list")
    names = set()
    for item in data["sources"]:
        if (
            not isinstance(item, dict)
            or not isinstance(item.get("sha256"), str)
            or not re.fullmatch(r"[0-9a-f]{64}", item["sha256"])
            or type(item.get("size")) is not int
            or item["size"] < 0
        ):
            raise ValueError("Invalid source archive checksum or size")
        safe_path(release, item.get("name"))
        name = item["name"].casefold()
        if name in names:
            raise ValueError(f"Duplicate source archive {item['name']!r}")
        names.add(name)
        validate_settings(item.get("settings"), data["stage1_mode"])
    validate_models(data["sources"], data["stage1_mode"])
    if verify:
        for name in required:
            if file_hash(release / name) != data["checksums"][name]:
                raise ValueError(f"Release checksum mismatch for {name}")
    return data
