"""Reconstruct a searchable workspace from a portable release and local source archives."""

from __future__ import annotations

import hashlib
import json
import shutil
from contextlib import closing
from pathlib import Path

import faiss
import numpy as np

from litkit.build.helpers import paper_input
from litkit.build.ingest_loop import iter_tar_articles
from litkit.config.paths import WorkspacePaths
from litkit.db.handoff import readable_database
from litkit.db.schema import init_db, set_stage1_mode, set_workspace_meta
from litkit.index.io import faiss_load, write_index
from litkit.ingest.ingest import _is_tar_path
from litkit.ingest.pubmed_bulk import record_name
from litkit.ingest.publication_types import publication_source
from litkit.portable import articles
from litkit.portable.record import SOURCE_SCHEMA, archive_checksum, archive_identity, file_hash
from litkit.portable.release import (
    check_index_metadata,
    digest,
    new_directory,
    read_manifest,
    remove_labels,
    safe_path,
)


class Rebuild:
    """Stage rows in SQLite before reconciling their FAISS labels. Memory scales by article."""

    def __init__(self, db, mapping, manifest):
        self.db = db
        self.mapping = mapping
        self.manifest = manifest
        self.sources = {s["name"]: s for s in manifest["sources"]}
        self.reassigned_file = False
        self.settings = {s["name"]: s["settings"] for s in manifest["sources"]}
        self.next_paper = mapping.execute("SELECT COALESCE(MAX(id),0)+1 FROM articles").fetchone()[
            0
        ]
        self.next_chunk = mapping.execute("SELECT COALESCE(MAX(id),0)+1 FROM passages").fetchone()[
            0
        ]
        self.report = {
            k: []
            for k in (
                "changed_sources",
                "missing_sources",
                "new_sources",
                "changed_papers",
                "missing_papers",
                "new_papers",
                "changed_chunks",
                "missing_chunks",
                "new_chunks",
                "cached_papers",
                "invalid_cached_papers",
            )
        }
        db.execute("PRAGMA temp_store=FILE")
        db.executescript(
            """
            CREATE TEMP TABLE owners(pmid TEXT, pmcid TEXT, pid INTEGER PRIMARY KEY);
            CREATE UNIQUE INDEX temp.owner_pmid ON owners(pmid) WHERE pmid IS NOT NULL;
            CREATE UNIQUE INDEX temp.owner_pmcid ON owners(pmcid) WHERE pmcid IS NOT NULL;
            CREATE TEMP TABLE picked(pid INTEGER PRIMARY KEY, priority INTEGER, verified INTEGER,
                                     uri TEXT, content_sha BLOB, allowed INTEGER);
            CREATE TEMP TABLE pubmed_fallbacks(source TEXT, member TEXT, uri TEXT, size INTEGER,
                mtime INTEGER, metadata TEXT, sha BLOB, unchanged INTEGER);
            CREATE TEMP TABLE shared(pid INTEGER PRIMARY KEY, source TEXT, member TEXT, uri TEXT,
                                     metadata TEXT, size INTEGER DEFAULT 0, mtime REAL DEFAULT 0, sha BLOB);
            CREATE INDEX temp.shared_location ON shared(source,member);
        """
        )
        db.executemany(
            "INSERT INTO owners VALUES(?,?,?)",
            (
                (meta.get("pmid") or None, meta.get("pmcid") or None, pid)
                for pid, meta in (
                    (pid, json.loads(value))
                    for pid, value in mapping.execute("SELECT id,metadata FROM articles")
                )
            ),
        )
        db.execute(SOURCE_SCHEMA)
        articles.prepare_shared_editions(mapping)
        db.executemany(
            "INSERT INTO shared(pid,source,member,uri,metadata) VALUES (?,?,?,?,?)",
            mapping.execute(
                """SELECT a.id,e.source,e.member,a.current_file,a.metadata FROM shared_editions e
                   JOIN articles a ON a.id=e.paper_id"""
            ),
        )
        self.has_shared_editions = db.execute("SELECT 1 FROM shared LIMIT 1").fetchone() is not None

    def resolve(self, name, member, meta, content_sha, unchanged):
        """A citation ID follows a renamed member; a reused filename cannot steal another ID."""
        match = self.mapping.execute(
            """SELECT a.id,CASE WHEN a.current_file=f.original THEN 4
                                WHEN a.current_file IS NULL THEN 2 ELSE 0 END,
                      f.original, a.metadata
               FROM files f JOIN articles a ON a.id=f.paper_id WHERE source=? AND member=?""",
            (name, member),
        ).fetchone()
        registered = (match[0], match[1], True) if match else None
        if unchanged and not self.has_shared_editions:
            return registered
        if (
            match
            and match[1] == 4
            and json.loads(match[3]).get("publication_source")
            == publication_source(match[2], content_sha).hex()
        ):
            return registered
        shared = {}
        if self.has_shared_editions:
            for pid, uri, value in self.db.execute(
                "SELECT pid,uri,metadata FROM shared WHERE source=? AND member=?", (name, member)
            ):
                metadata = json.loads(value)
                fingerprint = metadata.get("publication_source")
                if fingerprint and fingerprint == publication_source(uri, content_sha).hex():
                    return pid, 4, match is None
                shared[pid] = metadata
            if unchanged:
                # Legacy workspaces may lack raw XML fingerprints. Require both
                # a matching citation and the entire published set of text hashes.
                for pid, metadata in shared.items():
                    identifiers = [(meta.get(key), metadata.get(key)) for key in ("pmcid", "pmid")]
                    if (
                        not metadata.get("publication_source")
                        and any(a and a == b for a, b in identifiers)
                        and not any(a and b and a != b for a, b in identifiers)
                        and articles.verified_article(self.mapping, pid, meta, self.settings[name])
                    ):
                        return pid, 4, match is None
        if unchanged:
            # The release records the actual owner of every included member. A
            # repeated filename can have an earlier or skipped, unrelated citation.
            return registered
        pmid, pmcid = meta.get("pmid") or None, meta.get("pmcid") or None
        owners = self.db.execute(
            "SELECT pid,pmid,pmcid FROM owners WHERE pmid=? OR pmcid=?", (pmid, pmcid)
        ).fetchall()
        if len(owners) > 1:
            raise ValueError(f"Conflicting citation owners for {name}!/{member}")
        owner = owners[0] if owners else None
        if match and not owner:
            candidate = self.db.execute(
                "SELECT pid,pmid,pmcid FROM owners WHERE pid=?", (match[0],)
            ).fetchone()
            if not any(
                a and b and a != b for a, b in zip((pmid, pmcid), candidate[1:], strict=True)
            ):
                owner = candidate
        if owner:
            if any(a and b and a != b for a, b in zip((pmid, pmcid), owner[1:], strict=True)):
                raise ValueError(f"Inconsistent citation identifiers for {name}!/{member}")
            pid = owner[0]
            self.db.execute(
                "UPDATE owners SET pmid=COALESCE(pmid,?), pmcid=COALESCE(pmcid,?) WHERE pid=?",
                (pmid, pmcid, pid),
            )
        else:
            pid = self.next_paper
            self.next_paper += 1
            self.db.execute("INSERT INTO owners VALUES(?,?,?)", (pmid, pmcid, pid))
        if match and match[0] == pid:
            return registered
        if pid in shared:
            return pid, 4, match is None
        return pid, 1, True

    def ingest(
        self,
        name,
        member,
        uri,
        size,
        mtime,
        meta,
        settings,
        content_sha,
        *,
        cached_pid=None,
        unchanged=False,
        deferred=False,
    ):
        if cached_pid is None:
            owner = self.resolve(name, member, meta, content_sha, unchanged)
            if owner is None:
                return
            pid, priority, register_file = owner
        else:
            pid, priority = cached_pid, 4
            file_owner = self.mapping.execute(
                "SELECT paper_id FROM files WHERE source=? AND member=?", (name, member)
            ).fetchone()
            register_file = file_owner is None or file_owner[0] == pid
        old = self.mapping.execute(
            "SELECT doc_id,metadata,digest,current_file FROM articles WHERE id=?", (pid,)
        ).fetchone()
        allowed = articles.license_allowed(meta, self.manifest)
        if not old and not allowed:
            return
        prior = json.loads(old[1]) if old else {}
        if (
            old
            and self.manifest["licenses"]
            and allowed
            and meta.get("text_source") == "pubmed"
            and prior.get("text_source") != "pubmed"
            and cached_pid is None
            and not deferred
        ):
            # Decide which OA edition is current before using an independent abstract.
            # SQLite holds only the overlapping citations from license-filtered releases.
            self.db.execute(
                "INSERT INTO pubmed_fallbacks VALUES(?,?,?,?,?,?,?,?)",
                (
                    name,
                    member,
                    uri,
                    size,
                    mtime,
                    json.dumps(meta, ensure_ascii=False),
                    content_sha,
                    unchanged,
                ),
            )
            return
        if register_file:
            registered = self.db.execute(
                "INSERT OR IGNORE INTO files(path,size,mtime,paper_id,content_sha256) VALUES(?,?,?,?,?)",
                (uri, size, mtime, pid, content_sha),
            )
        previous = self.db.execute(
            "SELECT priority,verified,uri,content_sha,allowed FROM picked WHERE pid=?", (pid,)
        ).fetchone()
        exact = (
            old
            and old[3]
            and prior.get("publication_source") == publication_source(old[3], content_sha).hex()
        )
        if exact and priority == 4:
            verified = 3
        elif old and articles.verified_article(self.mapping, pid, meta, settings):
            # A historical alias can have the same XML with different chunk settings.
            consistent = all(
                not (meta.get(k) and prior.get(k) and meta[k] != prior[k])
                for k in ("pmid", "pmcid")
            )
            verified = 3 if exact else 2 if consistent else 1
        else:
            verified = 0
        if priority in (0, 2) and verified:
            priority = 3
        if not priority and meta.get("text_source") == "pubmed":
            # A withdrawn or unavailable PMC member can still have a current PubMed abstract.
            priority = 1
        if allowed and meta.get("text_source") == "jats-full-text":
            if not old:
                priority = 2  # A new citation may arrive in both PubMed and PMC.
            elif prior.get("text_source") == "pubmed":
                priority = 5  # Newly available body passages enrich the released abstract.
        previous_doc = None
        if previous:
            previous_doc = self.db.execute(
                "SELECT doc_id,pmid,pmcid,text_source FROM papers WHERE id=?", (pid,)
            ).fetchone()
        if (
            previous_doc
            and allowed
            and all(
                not (previous_doc[i] and meta.get(k) and previous_doc[i] != meta[k])
                for i, k in ((1, "pmid"), (2, "pmcid"))
            )
        ):
            # A losing abstract may carry the only PMCID for the selected full text.
            pmid = previous_doc[1] or meta.get("pmid")
            pmcid = previous_doc[2] or meta.get("pmcid")
            if (pmid or "", pmcid or "") != (previous_doc[1] or "", previous_doc[2] or ""):
                self.db.execute("UPDATE papers SET pmid=?,pmcid=? WHERE id=?", (pmid, pmcid, pid))
            prior.update(pmid=pmid, pmcid=pmcid)
        if not priority:
            return
        rank = (priority, verified)
        # An excluded authoritative OA edition bars older copies of its full text.
        # A separately permitted PubMed abstract may still represent the citation.
        fallback = bool(
            previous
            and not previous[4]
            and allowed
            and meta.get("text_source") == "pubmed"
            and rank < previous[:2]
        )
        earlier_owner = None
        if register_file and not registered.rowcount:
            earlier_owner = self.db.execute(
                """SELECT f.paper_id,p.priority,p.verified,p.uri FROM files f
                   LEFT JOIN picked p ON p.pid=f.paper_id WHERE f.path=? AND f.paper_id<>?""",
                (uri, pid),
            ).fetchone()
            if (
                earlier_owner
                and earlier_owner[3] == uri
                and earlier_owner[2]
                and earlier_owner[1:3] > rank
            ):
                return
        if previous:
            if (rank < previous[:2] and not fallback) or (
                rank == previous[:2] and previous[3] == content_sha
            ):
                return
            if rank == previous[:2] and previous[2] != uri and old:
                if verified:
                    return
                raise ValueError(f"Ambiguous source editions for paper {pid}: {uri}")
        # Repeated occurrences of the same member retain archive order when neither
        # the publisher fingerprint nor the release text can distinguish them.
        if not fallback:
            self.db.execute(
                "INSERT OR REPLACE INTO picked VALUES(?,?,?,?,?,?)",
                (pid, priority, verified, uri, content_sha, allowed),
            )
        if register_file:
            self.db.execute(
                "INSERT OR REPLACE INTO files(path,size,mtime,paper_id,content_sha256) VALUES(?,?,?,?,?)",
                (uri, size, mtime, pid, content_sha),
            )
        else:
            self.db.execute(
                "UPDATE shared SET size=?,mtime=?,sha=? WHERE pid=?",
                (size, mtime, content_sha, pid),
            )
        if earlier_owner:
            self.reassigned_file = True
        if previous:
            self.db.execute("DELETE FROM chunks WHERE paper_id=?", (pid,))
            self.db.execute("DELETE FROM papers WHERE id=?", (pid,))
        if not allowed:
            return
        doc_id = old[0] if old else uri
        if previous_doc and not old:
            doc_id = previous_doc[0]
        if (
            not old
            and self.mapping.execute("SELECT 1 FROM articles WHERE doc_id=?", (doc_id,)).fetchone()
        ):
            doc_id = f"portable:{pid}:{uri}"
        paper_text = paper_input(meta)
        metadata = {
            k: meta.get(k) or prior.get(k)
            for k in ("pmid", "pmcid", "doi", "authors", "journal", "year")
        }
        if unchanged or (exact and priority == 4):
            metadata.update(pmid=prior.get("pmid"), pmcid=prior.get("pmcid"))
        metadata.update(
            {
                k: meta.get(k)
                for k in (
                    "title",
                    "abstract",
                    "source_path",
                    "license",
                    "license_url",
                    "text_source",
                )
            }
        )
        references = meta.get("references")
        metadata.update(
            id=pid,
            doc_id=doc_id,
            build_member=uri,
            embedding_text=paper_text,
            references_json=(
                json.dumps(references, ensure_ascii=False) if references is not None else None
            ),
            in_index=int(
                bool(
                    old and old[2] == digest(paper_text) and self.manifest["stage1_mode"] != "none"
                )
            ),
        )
        metadata.update(articles.status_fields(meta, content_sha, old[3] if old else None, prior))
        metadata["publication_source"] = publication_source(uri, content_sha)
        cols = ",".join(metadata)
        self.db.execute(
            f"INSERT INTO papers({cols}) VALUES({','.join('?' for _ in metadata)})",
            tuple(metadata.values()),
        )
        expected = {
            o: (i, h)
            for i, o, h in self.mapping.execute(
                "SELECT id,ord,digest FROM passages WHERE paper_id=?", (pid,)
            )
        }
        for ordinal, text, page, section, refs in articles.passages(meta, settings):
            if ordinal in expected:
                cid, original_hash = expected[ordinal]
            else:
                cid, original_hash = self.next_chunk, None
                self.next_chunk += 1
            self.db.execute(
                """INSERT INTO chunks(id,paper_id,ord,text,page,section,cited_refs,in_index)
                               VALUES(?,?,?,?,?,?,?,?)""",
                (
                    cid,
                    pid,
                    ordinal,
                    text,
                    page,
                    section,
                    json.dumps(refs) if refs else None,
                    int(original_hash == digest(text)),
                ),
            )

    def read_sources(self, root):
        records = self.sources
        present = {
            p.relative_to(root).as_posix()
            for p in root.rglob("*")
            if p.is_file() and _is_tar_path(p)
        }
        self.report["missing_sources"] = sorted(records.keys() - present)
        if self.manifest["licenses"]:
            present.intersection_update(records)
        for name in sorted(present):
            path = safe_path(root, name)
            record = records.get(name)
            if record is None:
                configs = list(self.settings.values())
                if not configs or any(c != configs[0] for c in configs[1:]):
                    raise ValueError(f"Cannot infer build settings for new source {name}")
                self.report["new_sources"].append(name)
                config = configs[0]
            else:
                config = record["settings"]
            identity = archive_identity(path)
            checksum, size = archive_checksum(path, expected=identity)
            unchanged = record is not None and checksum == record["sha256"]
            if record and not unchanged:
                self.report["changed_sources"].append(name)
            self.db.execute(
                "INSERT INTO build_sources VALUES(?,?,?,?)",
                (str(path), checksum, size, json.dumps(config, sort_keys=True)),
            )

            def legacy_member(member_name, source):
                rows = self.mapping.execute(
                    """SELECT f.original,a.current_file,json_extract(a.metadata,'$.publication_source')
                       FROM files f JOIN articles a ON f.paper_id=a.id
                       WHERE f.source=?1 AND f.member=?2 UNION ALL
                       SELECT a.current_file,a.current_file,json_extract(a.metadata,'$.publication_source')
                       FROM shared_editions e JOIN articles a ON a.id=e.paper_id
                       WHERE e.source=?1 AND e.member=?2""",
                    (name, member_name),
                ).fetchall()
                if not rows or unchanged:
                    return bool(rows)
                fingerprints = [
                    (uri, fingerprint)
                    for uri, current, fingerprint in rows
                    if uri == current and fingerprint
                ]
                if not fingerprints:
                    return False
                # Repacking a tar preserves the original article and any status
                # supplied by a sidecar exactly when its own bytes still match.
                sha = hashlib.file_digest(source, "sha256").digest()
                source.seek(0)
                return any(
                    publication_source(uri, sha).hex() == fingerprint
                    for uri, fingerprint in fingerprints
                )

            for member, meta in iter_tar_articles(
                path,
                parse_workers=1,
                legacy_member=legacy_member,
                **articles.parser_options(config),
            ):
                key = record_name(member, meta)
                self.ingest(
                    name,
                    key,
                    f"tar://{path}!/{key}",
                    member.size,
                    member.mtime,
                    meta,
                    config,
                    member.content_sha256,
                    unchanged=unchanged,
                )
            if archive_identity(path) != identity:
                raise ValueError(f"Source changed while rebuilding {name}")
        for name, member, uri, size, mtime, value, sha, unchanged in self.db.execute(
            "SELECT * FROM pubmed_fallbacks ORDER BY rowid"
        ):
            self.ingest(
                name,
                member,
                uri,
                size,
                mtime,
                json.loads(value),
                self.settings[name],
                sha,
                unchanged=unchanged,
                deferred=True,
            )
        self.db.execute("DROP TABLE pubmed_fallbacks")
        if self.reassigned_file:
            # A repeated filename may have temporarily supplied an unrelated
            # article before we saw the verified edition. Retain its genuine aliases.
            self.db.execute(
                """CREATE TEMP TABLE unowned AS SELECT id FROM papers EXCEPT SELECT paper_id FROM files
                   EXCEPT SELECT e.pid FROM shared e JOIN picked p ON p.pid=e.pid
                         WHERE p.priority=4 AND p.verified>=2"""
            )
            self.db.execute("DELETE FROM chunks WHERE paper_id IN (SELECT id FROM unowned)")
            self.db.execute("DELETE FROM papers WHERE id IN (SELECT id FROM unowned)")
            self.db.execute("DELETE FROM picked WHERE pid IN (SELECT id FROM unowned)")

    def read_cache(self, cache, root):
        folder = articles.cache_path(cache, self.manifest, 0).parent
        checked = set()
        for path in folder.glob("*.xml"):
            number = path.stem.partition(".")[0]
            if not number.isascii() or not number.isdigit() or len(number) > 19:
                continue
            pid = int(number)
            if pid > 2**63 - 1 or pid in checked:
                continue
            checked.add(pid)
            row = self.mapping.execute(
                "SELECT metadata,current_file FROM articles WHERE id=?", (pid,)
            ).fetchone()
            if row is None:
                continue
            metadata = json.loads(row[0])
            if self.db.execute(
                "SELECT 1 FROM picked WHERE pid=? AND priority>=3", (pid,)
            ).fetchone():
                continue
            locations = articles.article_sources(self.mapping, pid)
            config = articles.settings_for_article(pid, locations, self.settings)
            complete = None
            invalid = False
            primary = articles.cache_path(cache, self.manifest, pid)
            for _, candidate in articles.cache_sources(primary, metadata):
                try:
                    raw, meta = articles.read_cached_article(
                        candidate, self.mapping, pid, metadata, config
                    )
                except FileNotFoundError:
                    continue
                except (ValueError, OSError):
                    invalid = True
                    continue
                if articles.license_allowed(meta, self.manifest) and articles.verified_article(
                    self.mapping, pid, meta, config
                ):
                    content_sha = hashlib.sha256(raw).digest()
                    if complete is None:
                        complete = meta, content_sha
                    if (
                        row[1]
                        and metadata.get("publication_source")
                        == publication_source(row[1], content_sha).hex()
                    ):
                        complete = meta, content_sha
                        break
            if complete is None:
                if invalid:
                    self.report["invalid_cached_papers"].append(pid)
                continue
            meta, content_sha = complete
            name, member = locations[0]
            uri = f"tar://{safe_path(root, name)}!/{member}"
            self.ingest(name, member, uri, 0, 0, meta, config, content_sha, cached_pid=pid)
            self.report["cached_papers"].append(pid)
            record = self.sources[name]
            self.db.execute(
                "INSERT OR IGNORE INTO build_sources VALUES(?,?,?,?)",
                (
                    str(safe_path(root, name)),
                    record["sha256"],
                    record["size"],
                    json.dumps(config, sort_keys=True),
                ),
            )

    def finish(self, release, paths):
        self.db.execute("DELETE FROM files WHERE paper_id NOT IN (SELECT id FROM papers)")
        if self.has_shared_editions:
            # A cached paper can be the only available occurrence of a shared path.
            self.db.execute(
                """INSERT OR IGNORE INTO files(path,size,mtime,paper_id,content_sha256)
                   SELECT p.build_member,e.size,e.mtime,p.id,e.sha FROM shared e
                   JOIN papers p ON p.id=e.pid ORDER BY e.pid"""
            )
        for table, original in (("papers", "articles"), ("chunks", "passages")):
            # Compare sorted streams in SQLite; no corpus-sized Python dictionaries.
            missing = self.report["missing_" + table]
            missing.extend(
                r[0]
                for r in self.db.execute(
                    f"SELECT id FROM shipped.{original} EXCEPT SELECT id FROM {table}"
                )
            )
            new = self.report["new_" + table]
            new.extend(
                r[0]
                for r in self.db.execute(
                    f"SELECT id FROM {table} EXCEPT SELECT id FROM shipped.{original}"
                )
            )
            changed = self.report["changed_" + table]
            if table == "papers":
                changed.extend(
                    pid
                    for pid, text, h in self.db.execute(
                        "SELECT p.id,p.embedding_text,a.digest FROM papers p JOIN shipped.articles a ON a.id=p.id"
                    )
                    if digest(text) != h
                )
            else:
                changed.extend(
                    r[0]
                    for r in self.db.execute(
                        "SELECT c.id FROM chunks c JOIN shipped.passages v ON v.id=c.id WHERE c.in_index=0"
                    )
                )
            if table not in self.manifest["indices"]:
                continue
            source, target = release / f"{table}.faiss", paths.indices_dir / f"{table}.faiss"
            shutil.copyfile(source, target)
            if file_hash(target) != self.manifest["checksums"][source.name]:
                raise ValueError(f"Release checksum mismatch for {source.name}")
            index = faiss_load(target)
            check_index_metadata(index, self.manifest["indices"][table], source.name)
            if not (missing or changed or new):
                del index
                continue
            discard = missing + changed
            remove_labels(index, discard)
            if index.ntotal != self.manifest["indices"][table]["count"] - len(discard):
                raise ValueError(f"Could not remove obsolete {table} vectors")
            if changed or new:
                model = articles.load_model(
                    table,
                    self.manifest["stage1_mode"],
                    articles.model_settings(self.manifest, table),
                )
                field = "embedding_text" if table == "papers" else "text"
                cursor = self.db.execute(
                    f"SELECT id,{field} FROM {table} WHERE in_index=0 ORDER BY id"
                )
                while rows := cursor.fetchmany(64):
                    ids, texts = zip(*rows, strict=True)
                    vectors = np.ascontiguousarray(model.encode(list(texts)), dtype=np.float32)
                    if vectors.shape != (len(rows), index.d) or not np.isfinite(vectors).all():
                        raise ValueError(f"Invalid {table} embedding shape or values")
                    faiss.normalize_L2(vectors)
                    index.add_with_ids(vectors, np.asarray(ids, dtype=np.int64))
                self.db.execute(f"UPDATE {table} SET in_index=1 WHERE in_index=0")
            write_index(index, target)
            del index


def rebuild_from_vectors(release, sources, workspace, *, cache=None):
    release, root = Path(release).resolve(), Path(sources).resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Source directory does not exist: {root}")
    manifest = read_manifest(release)
    mapping_path = release / "mapping.sqlite3"
    with new_directory(workspace) as stage, readable_database(mapping_path) as mapping:
        paths = WorkspacePaths.from_env_or_default(workspace_override=stage)
        paths.ensure_directories(quiet=True)
        with closing(init_db(paths.db_path)) as db:
            db.execute("ATTACH DATABASE ? AS shipped", (str(mapping_path),))
            restore = Rebuild(db, mapping, manifest)
            set_stage1_mode(db, manifest["stage1_mode"])
            if manifest["sources"]:
                models = {k: articles.model_settings(manifest, k) for k in manifest["indices"]}
                set_workspace_meta(db, "vector_release_models", json.dumps(models))
            restore.read_sources(root)
            if cache is not None:
                restore.read_cache(cache, root)
            restore.finish(release, paths)
            db.commit()
    return restore.report
