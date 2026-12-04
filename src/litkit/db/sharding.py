# litkit/db/sharding.py
"""Shard database management for distributed litkit builds."""

from __future__ import annotations

import json
import sqlite3
import sys
import time
from contextlib import ExitStack, contextmanager
from functools import partial
from pathlib import Path

from litkit.concurrent.locking import FileLock
from litkit.db.connection import commit_transaction, rollback_transaction
from litkit.db.handoff import consumed_output, finish_handoff, merged_checkpoints, readable_database, staged_shards, verify_checkpoint_revision, verify_output_markers
from litkit.db.publication import unpublished_shards
from litkit.db.queries import available_citation_ids, consolidate_owners, linked_owners, record_citation_link
from litkit.db.normalization import normalize_doi
from litkit.db.schema import (
    table_columns,
    DEFAULT_STAGE1_MODE,
    ensure_in_index_columns,
    ensure_paper_embedding_column,
    get_recorded_stage1_mode,
    optional_chunk_columns,
    optional_paper_columns,
    paper_embedding_column,
    set_stage1_mode,
)


# ---------------------------------------------------------------------------
# Shard Path Utilities
# ---------------------------------------------------------------------------


def shard_db_path(sqlite_dir: Path, shard_id: int) -> Path:
    """Return path to shard-specific SQLite database for producer mode.
    
    Args:
        sqlite_dir: Directory containing SQLite databases
        shard_id: Shard identifier
    
    Returns:
        Path to the shard database file
    """
    return sqlite_dir / f"litkit_shard_{shard_id:02d}.sqlite3"


def list_shard_dbs(sqlite_dir: Path) -> list[Path]:
    """List all shard SQLite databases in the sqlite directory.
    
    Args:
        sqlite_dir: Directory to search for shard databases
    
    Returns:
        List of paths to shard database files, sorted by name
    """
    if not sqlite_dir.exists():
        return []
    
    def shard_order(path):
        suffix = path.stem.removeprefix("litkit_shard_")
        return (int(suffix) if suffix.isdecimal() else -1, path.name)

    return sorted(sqlite_dir.glob("litkit_shard_*.sqlite3"), key=shard_order)


# ---------------------------------------------------------------------------
# Shard Merging
# ---------------------------------------------------------------------------


def _eprint(msg: str = "", *, end: str = "\n") -> None:
    """Print to stderr with flush."""
    sys.stderr.write(msg + end)
    try:
        sys.stderr.flush()
    except Exception:
        pass


class ShardDetachError(sqlite3.OperationalError):
    """A merged shard database could not be detached from the main connection."""


def merge_shard_databases(
    main_conn: sqlite3.Connection,
    delete_after_merge: bool = True,
    *,
    segment_dir: Path | tuple[Path, Path] | None = None,
) -> dict[str, int]:
    """Merge all per-shard SQLite databases into the main database.
    
    Uses ATTACH DATABASE + INSERT...SELECT for efficient bulk merging.
    The merge is idempotent: duplicate papers (same doc_id) and chunks 
    (same paper_id+ord) are skipped using INSERT OR IGNORE.
    
    Note: This function discovers shard databases from SQLITE_DIR which
    should be derived from the main database path.
    
    Args:
        main_conn: Connection to the main litkit.sqlite3 database
        delete_after_merge: If True, delete shard DBs after successful merge
        segment_dir: Combined output directory, or the separate (paper, chunk) directories
    
    Returns:
        Dict with merge statistics: {"papers": N, "chunks": M, "files": F, 
        "shards": S}
    """
    with merged_shard_databases(main_conn, delete_after_merge, segment_dir=segment_dir) as stats:
        return stats


@contextmanager
def producer_shard_lock(sqlite_dir, shard_id, lock_factory=FileLock, *, database_open=False):
    """Register the shard under the admission lock before opening its database."""
    # A duplicate producer waits outside admission so other shards can start.
    with lock_factory(sqlite_dir / f"producer_{shard_id}.queue"), ExitStack() as owner:
        with lock_factory(sqlite_dir / "producer-admission.lock"):
            owner.enter_context(lock_factory(sqlite_dir / f"producer_{shard_id}.lock"))
        finish_handoff(sqlite_dir, shard_id, database_open=database_open)
        yield


@contextmanager
def merged_shard_databases(
    main_conn: sqlite3.Connection,
    delete_after_merge: bool = True,
    *,
    lock_factory=FileLock,
    segment_dir: Path | tuple[Path, Path] | None = None,
):
    """Hold producer ownership through the merge and the caller's segment ingestion."""
    db_path = main_conn.execute("PRAGMA database_list").fetchone()[2]
    sqlite_dir = Path(db_path).parent if db_path else Path(".")
    with drained_producers(sqlite_dir, lock_factory):
        yield merge_drained_shards(main_conn, sqlite_dir, delete_after_merge, segment_dir)


@contextmanager
def drained_producers(sqlite_dir, lock_factory=FileLock):
    """Exclude new producers and finish transfers once every active producer exits."""
    with lock_factory(sqlite_dir / "producer-admission.lock"):
        # New producers cannot enter. Wait for each previously admitted
        # producer before discovering the databases, one descriptor at a time.
        for path in sqlite_dir.glob("producer_*.lock"):
            with lock_factory(path):
                pass
        for shard_id in staged_shards(sqlite_dir):
            finish_handoff(sqlite_dir, shard_id)
        yield


def merge_drained_shards(main_conn, sqlite_dir, delete_after_merge, segment_dir):
    """The caller holds producer admission until it has finished using the segments."""
    shards = list_shard_dbs(sqlite_dir)
    pending = unpublished_shards(shards, include_reservations=True)
    if pending:
        names = ", ".join(shard.name for shard in pending)
        raise RuntimeError(
            f"Cannot merge: {names} has unfinished batch publication or cleanup. "
            "Resume the interrupted producer in its original workspace and segment directory."
        )
    from litkit.segments.checkpoint import load_checkpoint
    from litkit.segments.metadata import verify_legacy_shard

    outputs = segment_dir
    if segment_dir is not None and not isinstance(segment_dir, tuple):
        outputs = (segment_dir, segment_dir)
    default_segments = sqlite_dir.parent / "emb_segments"
    legacy_outputs = outputs
    if outputs is None and sqlite_dir.name == "sqlite" and (
        default_segments.is_dir() or any(sqlite_dir.glob("build_checkpoint_shard_*.json"))
    ):
        legacy_outputs = (default_segments, default_segments)

    receipts = merged_checkpoints(main_conn)
    external = {}
    for path in sqlite_dir.glob("build_checkpoint_shard_*.json"):
        suffix = path.stem.removeprefix("build_checkpoint_shard_")
        if suffix.isdecimal():
            external[int(suffix)] = load_checkpoint(path)

    to_record = {}
    for shard in shards:
        suffix = shard.stem.removeprefix("litkit_shard_")
        if not suffix.isdecimal():
            continue
        shard_id = int(suffix)
        checkpoint = external.pop(shard_id, {})
        merged = receipts.pop(shard_id, None)
        with readable_database(shard) as source:
            saved = verify_checkpoint_revision(source, checkpoint, merged=merged)
            if outputs:
                current = saved or checkpoint
                verify_output_markers(current, *outputs, consumed=partial(consumed_output, current, merged, main_conn))
            if legacy_outputs:
                verify_legacy_shard(source, shard_id, *legacy_outputs, merged_db=main_conn)
        if saved or checkpoint.get("segment_output"):
            to_record[shard] = (shard_id, json.dumps(checkpoint or saved))

    if outputs:
        # A previous merge may already have deleted the source shard. Its
        # durable receipt still identifies the required outputs without JSON.
        for shard_id in receipts.keys() | external.keys():
            current = external.get(shard_id)
            saved = receipts.get(shard_id)
            if saved and current and saved.get("producer_revision") != current.get("producer_revision"):
                raise RuntimeError("The checkpoint and merged shard database describe different batches.")
            verify_output_markers(
                saved or current, *outputs, consumed=partial(consumed_output, saved or current, saved, main_conn)
            )
    return _merge_locked_shards(main_conn, shards, delete_after_merge, to_record)


def _merge_revised_papers(conn, shard, mapping, since):
    """Refresh retrieval text only for articles revised since this shard's last merge."""
    has_revisions = conn.execute(f"SELECT 1 FROM {shard}.sqlite_master WHERE name='producer_revisions'").fetchone()
    if not has_revisions and not conn.execute(f"SELECT 1 FROM {mapping} WHERE new_alias LIMIT 1").fetchone():
        return 0
    join = f"LEFT JOIN {shard}.producer_revisions r ON r.paper_id=p.id" if has_revisions else ""
    sequence = "r.sequence" if has_revisions else "0"
    p_cols = optional_paper_columns(conn, shard)
    c_cols = optional_chunk_columns(conn, shard)
    c_cols_bare = optional_chunk_columns(conn, shard, alias="")
    inserted = 0
    revisions = conn.execute(f"""
        SELECT m.history_only, m.new_alias, p.doc_id, m.main_pid, p.id, dest.doc_id, p.pmid, p.pmcid, p.title, p.abstract,
               {p_cols['source_path']}, {p_cols['doi']}, {p_cols['year']}, {p_cols['authors']}, {p_cols['journal']}, {p_cols['references_json']},
               {p_cols['license']}, {p_cols['license_url']}, {p_cols['build_member']}, {p_cols['text_source']},
               {p_cols['publication_source']}, {p_cols['article_type']}, {p_cols['publication_types']}, {p_cols['retracted']},
               COALESCE(p.embedding_text, (SELECT c.text FROM {shard}.chunks c
                          WHERE c.paper_id=p.id AND c.ord=-1 ORDER BY c.id DESC LIMIT 1))
        FROM {shard}.papers p JOIN {mapping} m ON m.shard_pid=p.id
        JOIN papers dest ON dest.id=m.main_pid {join}
        WHERE m.new_alias OR {sequence} > ?
        -- A later occurrence replaces its chunks even when its local paper_id
        -- is older than another alias which resolves to the same main paper.
        ORDER BY m.main_pid, (SELECT MAX(c.id) FROM {shard}.chunks c WHERE c.paper_id=p.id)
    """, (since,))
    for (
        history_only, new_alias, source_doc,
        main_id,
        local_id,
        doc_id,
        pmid,
        pmcid,
        title,
        abstract,
        source_path,
        doi,
        year,
        authors,
        journal,
        references_json,
        license_name, license_url, build_member, text_source,
        publication_source, article_type, publication_types, retracted,
        embedding_text,
    ) in revisions:
        if (history_only or new_alias) and doi and not (pmid and pmcid):
            # A preceding alias in this ordered batch may just have supplied
            # the DOI. Check the current row before accepting another value.
            known_pmid, known_pmcid, known_doi = conn.execute(
                "SELECT pmid,pmcid,doi FROM papers WHERE id=?", (main_id,)
            ).fetchone()
            if known_pmid and known_pmcid and known_doi and normalize_doi(doi) != normalize_doi(known_doi):
                raise ValueError(
                    f"Conflicting citation metadata for PMID {known_pmid}, PMCID {known_pmcid}: "
                    f"{source_doc} has DOI {doi}, while {doc_id} has DOI {known_doi}."
                )
        conn.execute("INSERT OR IGNORE INTO merged_paper_revisions(paper_id) VALUES (?)", (main_id,))
        if history_only:
            # Import any citation fields the bridge lacked but preserve its text,
            # passages, and bibliography. The files mapping below retains the archive.
            pmid, pmcid = available_citation_ids(doc_id, pmid, pmcid, conn)
            conn.execute("""UPDATE papers SET pmid=coalesce(nullif(pmid,''),?),
                pmcid=coalesce(nullif(pmcid,''),?), doi=COALESCE(NULLIF(doi,''),?),
                year=COALESCE(year,?), authors=COALESCE(NULLIF(authors,''),?),
                journal=COALESCE(NULLIF(journal,''),?) WHERE id=?""",
                (pmid, pmcid, doi, year, authors, journal, main_id))
            continue
        pmid, pmcid = available_citation_ids(doc_id, pmid, pmcid, conn)
        # Status belongs to the revision supplying the text. A legacy
        # revision has unknown status and cannot authorize an earlier sidecar.
        conn.execute("""
            UPDATE papers SET in_index=CASE WHEN COALESCE(embedding_text,
                (SELECT text FROM chunks WHERE paper_id=:id AND ord=-1 ORDER BY id DESC LIMIT 1)
            ) IS :input THEN in_index ELSE 0 END,
                title=:title, abstract=:abstract, source_path=:source, embedding_text=:input, references_json=:refs,
                license=:license, license_url=:url, build_member=:member, text_source=:text_source,
                publication_source=:publication_source, article_type=:article_type,
                publication_types=:types, retracted=:retracted,
                doi=COALESCE(NULLIF(:doi,''), doi),
                year=COALESCE(:year, year),
                authors=COALESCE(NULLIF(:authors,''), authors),
                journal=COALESCE(NULLIF(:journal,''), journal),
                pmid=COALESCE(NULLIF(pmid,''), :pmid), pmcid=COALESCE(NULLIF(pmcid,''), :pmcid) WHERE id=:id
        """, {"title": title, "abstract": abstract, "source": source_path, "input": embedding_text, "refs": references_json,
              "license": license_name, "url": license_url, "member": build_member, "text_source": text_source,
              "publication_source": publication_source, "article_type": article_type, "types": publication_types, "retracted": retracted,
              "doi": doi, "year": year, "authors": authors, "journal": journal,
              "id": main_id, "pmid": pmid, "pmcid": pmcid})
        inserted += conn.execute(f"""
            INSERT INTO chunks(paper_id, ord, text, page, section, cited_refs, in_index)
            SELECT ?, c.ord, c.text, {c_cols['page']}, {c_cols['section']}, {c_cols['cited_refs']}, 0 FROM {shard}.chunks c WHERE c.paper_id=?
              AND NOT EXISTS (SELECT 1 FROM chunks m WHERE m.paper_id=? AND m.ord=c.ord)
        """, (main_id, local_id, main_id)).rowcount
        source = conn.execute(
            f"SELECT text, {c_cols_bare['page']}, {c_cols_bare['section']}, {c_cols_bare['cited_refs']}, ord FROM {shard}.chunks WHERE paper_id=?",
            (local_id,),
        )
        conn.executemany("UPDATE chunks SET in_index=CASE WHEN text=? THEN in_index ELSE 0 END, "
                         "text=?, page=?, section=?, cited_refs=? WHERE paper_id=? AND ord=?",
                         ((text, text, page, section, refs, main_id, ordinal) for text, page, section, refs, ordinal in source))
        obsolete = conn.execute(f"""
            SELECT id FROM chunks WHERE paper_id=? AND (
                ord NOT IN (SELECT ord FROM {shard}.chunks WHERE paper_id=?)
                OR id NOT IN (SELECT MAX(id) FROM chunks WHERE paper_id=? GROUP BY ord)
            )
        """, (main_id, local_id, main_id)).fetchall()
        if obsolete:
            # The FAISS writer can remove these IDs after this SQLite merge
            # commits, including on a retry after the source shard was deleted.
            conn.execute("CREATE TABLE IF NOT EXISTS obsolete_chunk_vectors (id INTEGER PRIMARY KEY)")
            conn.executemany("INSERT OR IGNORE INTO obsolete_chunk_vectors VALUES (?)", obsolete)
            conn.executemany("DELETE FROM chunks WHERE id=?", obsolete)
    return inserted


def _merge_locked_shards(main_conn, shard_dbs, delete_after_merge, to_record):
    if not shard_dbs:
        return {"papers": 0, "chunks": 0, "files": 0, "shards": 0}
    ensure_in_index_columns(main_conn)
    ensure_paper_embedding_column(main_conn)
    
    _eprint(
        f"[merge] Found {len(shard_dbs)} shard database(s) to merge "
        "(using bulk SQL)"
    )
    
    stats = {"papers": 0, "chunks": 0, "files": 0, "shards": 0}
    main_cur = main_conn.cursor()
    
    for shard_idx, shard_db in enumerate(shard_dbs):
        _eprint(f"[merge] Processing {shard_db.name}...")
        t0 = time.time()
        
        # Use unique alias per shard to avoid "database already in use"
        shard_alias = f"shard_db_{shard_idx}"
        # Use unique temp table name per shard for safety
        temp_map_table = f"_shard_paper_map_{shard_idx}"
        
        try:
            # ATTACH the shard database for bulk operations
            main_cur.execute(
                f"ATTACH DATABASE ? AS {shard_alias}", (str(shard_db),)
            )
            
            try:
                if not main_conn.in_transaction:
                    main_conn.execute("BEGIN")
                # Count rows before merge for statistics
                papers_before = main_cur.execute(
                    "SELECT COUNT(*) FROM papers"
                ).fetchone()[0]
                files_before = main_cur.execute(
                    "SELECT COUNT(*) FROM files"
                ).fetchone()[0]

                shard_mode = get_recorded_stage1_mode(main_conn, shard_alias)
                main_mode = get_recorded_stage1_mode(main_conn)
                shard_has_papers = (
                    main_cur.execute(f"SELECT 1 FROM {shard_alias}.papers LIMIT 1").fetchone()
                    is not None
                )
                effective_shard = (
                    shard_mode
                    if shard_mode is not None
                    else (DEFAULT_STAGE1_MODE if shard_has_papers else None)
                )
                effective_main = (
                    main_mode
                    if main_mode is not None
                    else (DEFAULT_STAGE1_MODE if papers_before > 0 else None)
                )
                if (
                    effective_shard is not None
                    and effective_main is not None
                    and effective_shard != effective_main
                ):
                    raise RuntimeError(
                        f"Cannot merge {shard_db.name}: shard uses stage1_mode={effective_shard!r}, "
                        f"but workspace uses stage1_mode={effective_main!r}."
                    )
                if main_mode is None and effective_shard is not None:
                    set_stage1_mode(main_conn, effective_shard)
                
                p_cols = optional_paper_columns(main_conn, shard_alias)
                c_cols = optional_chunk_columns(main_conn, shard_alias)
                source_path = p_cols["source_path"]
                page = c_cols["page"]
                section = c_cols["section"]

                embedding_text = paper_embedding_column(main_conn, shard_alias)

                if main_cur.execute(f"SELECT 1 FROM {shard_alias}.sqlite_master WHERE name='build_sources'").fetchone():
                    from litkit.portable.record import SOURCE_SCHEMA
                    main_cur.execute(SOURCE_SCHEMA)
                    main_cur.execute(f"INSERT OR IGNORE INTO build_sources SELECT * FROM {shard_alias}.build_sources")
                # 1) BULK MERGE PAPERS
                # Insert papers that don't already exist (by doc_id)
                main_cur.execute(f"""
                    INSERT OR IGNORE INTO papers(
                        doc_id, pmid, pmcid, doi, year, authors, journal, title, abstract, source_path, embedding_text, references_json, license, license_url, build_member, text_source, publication_source, article_type, publication_types, retracted, in_index
                    )
                    SELECT p.doc_id, p.pmid, p.pmcid, {p_cols['doi']}, {p_cols['year']}, {p_cols['authors']}, {p_cols['journal']},
                           p.title, p.abstract, {source_path}, {embedding_text}, {p_cols['references_json']},
                           {p_cols['license']}, {p_cols['license_url']}, {p_cols['build_member']}, {p_cols['text_source']},
                           {p_cols['publication_source']}, {p_cols['article_type']}, {p_cols['publication_types']}, {p_cols['retracted']}, 0
                    FROM {shard_alias}.papers p
                    WHERE p.doc_id IS NOT NULL
                      AND p.doc_id != ''
                      AND NOT EXISTS (
                          SELECT 1 FROM papers m WHERE m.doc_id = p.doc_id
                      )
                """)
                
                # A newly supplied pair may bridge two previously independent
                # main rows. This merge transaction also journals their vector IDs.
                bridges = main_cur.execute(f"""
                    SELECT s.pmid,s.pmcid,{p_cols['doi'].replace('p.', 's.')}
                    FROM {shard_alias}.papers s
                    LEFT JOIN papers a ON a.pmid=s.pmid AND a.pmid<>''
                    LEFT JOIN papers b ON b.pmcid=s.pmcid AND b.pmcid<>''
                    WHERE s.pmid<>'' AND s.pmcid<>'' AND a.id IS NOT b.id
                """).fetchall()
                for pmid, pmcid, doi in bridges:
                    owners, new_link = linked_owners(main_cur, pmid, pmcid, doi)
                    if len(owners) == 2:
                        consolidate_owners(main_cur, owners, queue_vectors=True)
                    if new_link:
                        record_citation_link(main_cur, owners[0][0])

                # 2) BULK MERGE CHUNKS
                # Create temp table to map shard paper_id -> main paper_id
                main_cur.execute(f"DROP TABLE IF EXISTS {temp_map_table}")
                main_cur.execute(f"""
                    CREATE TEMP TABLE {temp_map_table} (
                        shard_pid INTEGER PRIMARY KEY, main_pid INTEGER NOT NULL, new_alias INTEGER DEFAULT 0, history_only INTEGER DEFAULT 0
                    )
                """)
                main_cur.execute(f"""
                    INSERT INTO {temp_map_table}(shard_pid, main_pid)
                    SELECT s.id, m.id FROM {shard_alias}.papers s JOIN papers m ON m.doc_id=s.doc_id
                    WHERE s.doc_id IS NOT NULL AND s.doc_id != ''
                """)
                # Independent producers can assign different archive paths to the
                # same identifier before either has been merged into the main DB.
                aliases = main_cur.execute(f"""
                    SELECT s.id, s.doc_id, COALESCE(pmc.id, pub.id) FROM {shard_alias}.papers s
                    LEFT JOIN papers pmc ON pmc.pmcid=s.pmcid AND pmc.pmcid<>''
                    LEFT JOIN papers pub ON pub.pmid=s.pmid AND pub.pmid<>''
                    WHERE s.doc_id<>'' AND s.id NOT IN (SELECT shard_pid FROM {temp_map_table})
                """).fetchall()
                for local_id, path, main_id in aliases:
                    if main_id is None or shard_db not in to_record:
                        raise RuntimeError(f"Cannot verify overlapping article {path} in {shard_db.name}. "
                                           "Rebuild this shard from the original archives before merging.")
                    known = main_cur.execute("SELECT 1 FROM files WHERE path=? AND paper_id=?", (path, main_id)).fetchone()
                    main_cur.execute(f"INSERT INTO {temp_map_table}(shard_pid,main_pid,new_alias) VALUES (?, ?, ?)", (local_id, main_id, not known))

                linked_source = main_cur.execute(
                    f"SELECT 1 FROM {shard_alias}.sqlite_master WHERE name='paper_citation_links'"
                ).fetchone()
                unlinked = ""
                if linked_source:
                    main_cur.execute("CREATE TABLE IF NOT EXISTS paper_citation_links (paper_id INTEGER PRIMARY KEY)")
                    main_cur.execute(f"""INSERT OR IGNORE INTO paper_citation_links
                        SELECT m.main_pid FROM {shard_alias}.paper_citation_links l
                        JOIN {temp_map_table} m ON m.shard_pid=l.paper_id""")
                    unlinked = f"AND shard_pid NOT IN (SELECT paper_id FROM {shard_alias}.paper_citation_links)"
                if main_cur.execute("SELECT 1 FROM sqlite_master WHERE name='paper_citation_links'").fetchone():
                    # An independently queued partial record cannot displace a published
                    # bridge. Later producers that observed the link may revise it.
                    main_cur.execute(f"""UPDATE {temp_map_table} SET history_only=1
                        WHERE main_pid IN (SELECT paper_id FROM paper_citation_links)
                        AND shard_pid IN (SELECT id FROM {shard_alias}.papers
                                          WHERE NULLIF(pmid,'') IS NULL OR NULLIF(pmcid,'') IS NULL)
                        {unlinked}""")

                # Keep richer OA content whichever producer is consumed first.
                if p_cols["text_source"] != "NULL":
                    main_cur.execute(f"""UPDATE {temp_map_table} AS m SET history_only=1
                        FROM {shard_alias}.papers s JOIN papers d
                        WHERE m.shard_pid=s.id AND m.main_pid=d.id AND s.text_source='pubmed'
                        AND (d.text_source='jats-full-text' OR (d.text_source IS NULL AND EXISTS
                            (SELECT 1 FROM chunks c WHERE c.paper_id=d.id AND c.ord>=0
                             AND coalesce(c.section,'')!='Abstract')))""")
                    main_cur.execute(f"""UPDATE {temp_map_table} AS m SET history_only=0
                        FROM {shard_alias}.papers s JOIN papers d
                        WHERE m.shard_pid=s.id AND m.main_pid=d.id
                        AND s.text_source='jats-full-text' AND d.text_source='pubmed'""")

                # Insert chunks with remapped paper_id
                main_cur.execute("CREATE TABLE IF NOT EXISTS merged_paper_revisions (paper_id INTEGER PRIMARY KEY)")
                main_cur.execute(f"""
                    INSERT OR IGNORE INTO chunks(paper_id, ord, text, page, section, cited_refs, in_index)
                    SELECT pm.main_pid, c.ord, c.text, {page}, {section}, {optional_chunk_columns(main_conn, shard_alias)['cited_refs']}, 0
                    FROM {shard_alias}.chunks c
                    JOIN {temp_map_table} pm ON pm.shard_pid = c.paper_id
                    WHERE NOT pm.history_only AND NOT pm.new_alias AND pm.main_pid NOT IN (SELECT paper_id FROM merged_paper_revisions)
                    AND NOT EXISTS (
                        SELECT 1 FROM chunks mc 
                        WHERE mc.paper_id = pm.main_pid AND mc.ord = c.ord
                    )
                """)
                chunks_merged = main_cur.rowcount

                if shard_db in to_record:
                    shard_id = to_record[shard_db][0]
                    previous = merged_checkpoints(main_conn, shard_id).get(shard_id, {})
                    chunks_merged += _merge_revised_papers(
                        main_conn, shard_alias, temp_map_table, previous.get("segment_sequence", 0)
                    )
                    if main_cur.execute(
                        f"SELECT 1 FROM {shard_alias}.sqlite_master WHERE name='publication_refreshes'"
                    ).fetchone():
                        # Detached producers may have only a metadata change for
                        # a paper already merged into the main DB. Only the
                        # latest archive's member owns its publication metadata.
                        main_cur.execute(f"""
                            UPDATE papers AS p
                            SET article_type=r.article_type, publication_types=r.types, retracted=r.retracted
                            FROM {shard_alias}.publication_refreshes r
                            JOIN files f ON f.path=r.path
                            WHERE p.id=f.paper_id AND p.publication_source=r.source AND r.sequence>?
                        """, (previous.get("segment_sequence", 0),))
                
                # 3) BULK MERGE FILES
                # Insert/replace files with remapped paper_id
                hash_column = "sf.content_sha256" if "content_sha256" in table_columns(main_conn,"files",shard_alias) else "NULL"
                main_cur.execute(f"""
                    INSERT OR REPLACE INTO files(path, size, mtime, paper_id, content_sha256)
                    SELECT sf.path, sf.size, sf.mtime, pm.main_pid, {hash_column}
                    FROM {shard_alias}.files sf
                    JOIN {temp_map_table} pm ON pm.shard_pid = sf.paper_id
                """)
                
                if main_cur.execute(f"SELECT 1 FROM {shard_alias}.sqlite_master WHERE name='paper_doc_aliases'").fetchone():
                    main_cur.execute("CREATE TABLE IF NOT EXISTS paper_doc_aliases (doc_id TEXT PRIMARY KEY, paper_id INTEGER NOT NULL)")
                    main_cur.execute(f"""INSERT OR REPLACE INTO paper_doc_aliases
                        SELECT a.doc_id, m.main_pid FROM {shard_alias}.paper_doc_aliases a
                        JOIN {temp_map_table} m ON m.shard_pid=a.paper_id""")

                # Drop temp table immediately after use
                main_cur.execute(f"DROP TABLE IF EXISTS {temp_map_table}")

                # Count rows after merge for statistics
                papers_after = main_cur.execute(
                    "SELECT COUNT(*) FROM papers"
                ).fetchone()[0]
                files_after = main_cur.execute(
                    "SELECT COUNT(*) FROM files"
                ).fetchone()[0]
                
                papers_merged = papers_after - papers_before
                files_merged = files_after - files_before
                
                stats["papers"] += papers_merged
                stats["chunks"] += chunks_merged
                stats["files"] += files_merged
                stats["shards"] += 1
                
                elapsed = time.time() - t0
                _eprint(
                    f"[merge] {shard_db.name}: +{papers_merged} papers, "
                    f"+{chunks_merged} chunks, +{files_merged} files "
                    f"({elapsed:.1f}s)"
                )

                if shard_db in to_record:
                    main_cur.execute(
                        "CREATE TABLE IF NOT EXISTS merged_shard_checkpoints ("
                        "shard_id INTEGER PRIMARY KEY, checkpoint TEXT NOT NULL)"
                    )
                    main_cur.execute(
                        "INSERT OR REPLACE INTO merged_shard_checkpoints VALUES (?, ?)", to_record[shard_db]
                    )

                # Commit this shard before detaching or deleting its only copy.
                commit_transaction(main_conn)
            except BaseException:
                rollback_transaction(main_conn)
                raise
            finally:
                try:
                    main_cur.execute(f"DETACH DATABASE {shard_alias}")
                except sqlite3.Error as error:
                    raise ShardDetachError(f"could not detach {shard_db.name}: {error}") from error

            # Delete shard DB after successful merge
            if delete_after_merge:
                try:
                    shard_db.unlink()
                    _eprint(f"[merge] Deleted {shard_db.name}")
                except Exception as e:
                    _eprint(
                        f"[merge] WARNING: could not delete {shard_db.name}: {e}"
                    )

        except Exception as e:
            _eprint(
                f"[merge] ERROR processing {shard_db.name}: "
                f"{e.__class__.__name__}: {e}"
            )
            raise

    _eprint(
        f"[merge] Complete: {stats['papers']} papers, {stats['chunks']} chunks, "
        f"{stats['files']} files from {stats['shards']} shard(s)"
    )
    return stats
