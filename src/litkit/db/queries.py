# litkit/db/queries.py
"""Query helpers for papers, chunks, and files in litkit."""

from __future__ import annotations

import sqlite3
from typing import TYPE_CHECKING
from litkit.db.normalization import normalize_doi
from litkit.progress import eprint

if TYPE_CHECKING:
    import os

# ---------------------------------------------------------------------------
# File Processing Queries
# ---------------------------------------------------------------------------


def already_processed(
    cur: sqlite3.Cursor,
    fpath: str,
    st,
    *,
    require_indexed: bool = False,
) -> bool:
    """Check if file at `fpath` with current stat `st` was already ingested.
    
    Returns True if the file exists in the files table with matching
    size and mtime, indicating it doesn't need reprocessing.
    
    Args:
        cur: Database cursor
        fpath: File path to check
        st: SimpleNamespace or os.stat() result with st_size and st_mtime attributes
    
    Returns:
        True if file was already processed with same size/mtime
    """
    checksum = getattr(st, "content_sha256", None)
    hash_column = ", f.content_sha256" if checksum else ""
    if require_indexed:
        # A SQLite-only worker can register files without ever writing vectors.
        cur.execute(f"""
            SELECT f.size, f.mtime{hash_column} FROM files f JOIN papers p ON p.id=f.paper_id
            WHERE f.path=? AND p.in_index=1
              AND EXISTS (SELECT 1 FROM chunks c WHERE c.paper_id=p.id)
              AND NOT EXISTS (SELECT 1 FROM chunks c WHERE c.paper_id=p.id AND c.in_index IS NOT 1)
        """, (fpath,))
    else:
        cur.execute(f"SELECT f.size, f.mtime{hash_column} FROM files f WHERE path=?", (fpath,))
    row = cur.fetchone()
    if row is None:
        return False
    if checksum:
        return row[2] == checksum
    size, mtime = row
    return size == st.st_size and abs(mtime - st.st_mtime) < 1e-6


def register_file(
    cur: sqlite3.Cursor,
    fpath: str,
    paper_id: int,
    st,
) -> None:
    """Insert/replace the (path, size, mtime, paper_id) record in files table.
    
    Args:
        cur: Database cursor
        fpath: File path
        paper_id: Associated paper ID
        st: SimpleNamespace or os.stat() result with st_size and st_mtime
    """
    checksum = getattr(st, "content_sha256", None)
    if checksum:
        cur.execute("INSERT OR REPLACE INTO files(path,size,mtime,paper_id,content_sha256) VALUES(?,?,?,?,?)",
                    (fpath, st.st_size, st.st_mtime, paper_id, checksum))
        return
    cur.execute(
        "INSERT OR REPLACE INTO files(path, size, mtime, paper_id) "
        "VALUES (?, ?, ?, ?)",
        (fpath, st.st_size, st.st_mtime, paper_id),
    )


def linked_owners(reader, pmid, pmcid, doi=None, *, merged=None):
    """Verify both ends of a supplied link, including owners in the consumer DB.

    Return matching local owners (PMCID first) and whether the pair adds a link.
    A producer preserves the verified pair for the consumer even when one owner
    is still in an unmerged shard.
    """
    if not pmid or not pmcid:
        return [], False
    local = []
    records = []
    matches = []
    for source in (reader, merged):
        if source is None:
            continue
        rows = source.execute(
            "SELECT id,doc_id,pmid,pmcid FROM papers WHERE (pmid=? AND pmid<>'') "
            "OR (pmcid=? AND pmcid<>'')", (pmid, pmcid),
        ).fetchall()
        if source is reader:
            local = rows
        records.extend(rows)
        if rows:
            matches.append((source, rows))

    dois = {normalize_doi(doi)} if doi else set()
    inconsistent_ids = any((r[2] and r[2] != pmid) or (r[3] and r[3] != pmcid) for r in records)
    # A revision can correct a DOI already associated with this exact pair.
    # Do not use inconsistent DOIs as evidence for a newly supplied link.
    new_link = any(not r[2] or not r[3] for r in records)
    if new_link:
        for source, rows in matches:
            if "doi" in {r[1] for r in source.execute("PRAGMA table_info(papers)")}:
                ids = [row[0] for row in rows]
                placeholders = ",".join("?" for _ in ids)
                dois.update(normalize_doi(value) for value, in source.execute(
                    f"SELECT doi FROM papers WHERE id IN ({placeholders})", ids,
                ) if value)
    if inconsistent_ids or (new_link and len(dois) > 1):
        raise ValueError(f"Conflicting citation metadata for PMID {pmid}, PMCID {pmcid}. "
                         f"Review the existing paper records {records!r} and DOIs {sorted(dois)!r}.")
    return sorted(local, key=lambda r: r[3] != pmcid), new_link


def record_citation_link(cur, pid):
    """Record a verified link so older one-identifier shards remain historical."""
    cur.execute("CREATE TABLE IF NOT EXISTS paper_citation_links (paper_id INTEGER PRIMARY KEY)")
    cur.execute("INSERT OR IGNORE INTO paper_citation_links VALUES (?)", (pid,))


def consolidate_owners(cur, owners, *, queue_vectors):
    """Move file history to the PMCID owner and retire the PMID-only revision."""
    keep, drop = owners
    winner, loser = keep[0], drop[0]
    obsolete = [r[0] for r in cur.execute("SELECT id FROM chunks WHERE paper_id=?", (loser,))]
    cur.execute("CREATE TABLE IF NOT EXISTS paper_doc_aliases (doc_id TEXT PRIMARY KEY, paper_id INTEGER NOT NULL)")
    cur.execute("UPDATE paper_doc_aliases SET paper_id=? WHERE paper_id=?", (winner, loser))
    if drop[1]:
        cur.execute("INSERT OR REPLACE INTO paper_doc_aliases VALUES (?,?)", (drop[1], winner))
    cur.execute("UPDATE files SET paper_id=? WHERE paper_id=?", (winner, loser))
    if queue_vectors:
        cur.execute("CREATE TABLE IF NOT EXISTS obsolete_paper_vectors (id INTEGER PRIMARY KEY)")
        cur.execute("INSERT OR IGNORE INTO obsolete_paper_vectors VALUES (?)", (loser,))
        cur.execute("CREATE TABLE IF NOT EXISTS obsolete_chunk_vectors (id INTEGER PRIMARY KEY)")
        cur.executemany("INSERT OR IGNORE INTO obsolete_chunk_vectors VALUES (?)", ((i,) for i in obsolete))
    for table in ("producer_revisions", "merged_paper_revisions", "paper_citation_links"):
        if cur.execute("SELECT 1 FROM sqlite_master WHERE name=?", (table,)).fetchone():
            cur.execute(f"DELETE FROM {table} WHERE paper_id=?", (loser,))
    # Preserve citation metadata supplied by only one earlier archive. A newer
    # verified revision can replace these values through the regular update path.
    for column in ("doi", "year", "authors", "journal"):
        cur.execute(f"UPDATE papers SET {column}=COALESCE(NULLIF({column},''), "
                    f"(SELECT {column} FROM papers WHERE id=?)) WHERE id=?", (loser, winner))
    cur.execute("DELETE FROM chunks WHERE paper_id=?", (loser,))
    cur.execute("DELETE FROM papers WHERE id=?", (loser,))
    cur.execute("UPDATE papers SET pmid=? WHERE id=?", (drop[2], winner))
    return loser, obsolete


def available_citation_ids(doc_id, pmid, pmcid, *readers):
    """Keep an established identifier with its owner when an archive links two records."""
    def available(column, value):
        if value:
            for reader in readers:
                if reader is None:
                    continue
                owner = reader.execute(
                    f"SELECT doc_id FROM papers p WHERE {column}=? AND {column}<>'' AND doc_id IS NOT ? "
                    "AND NOT EXISTS (SELECT 1 FROM files f WHERE f.path=? AND f.paper_id=p.id)",
                    (value, doc_id, doc_id),
                ).fetchone()
                if owner:
                    eprint(f"[ingest] {column.upper()} {value} is already assigned to {owner[0]}. "
                           f"Keeping its existing association while updating {doc_id}.")
                    return ""
        return value

    return available("pmid", pmid), available("pmcid", pmcid)


# ---------------------------------------------------------------------------
# Paper/Chunk ID Map Preloading
# ---------------------------------------------------------------------------


def preload_paper_id_map(conn: sqlite3.Connection) -> dict[str, int]:
    """Preload doc_id → paper_id mapping for O(1) lookups.
    
    Used during segment ingestion to quickly map document IDs to
    database primary keys without repeated queries.
    
    Args:
        conn: Database connection
    
    Returns:
        Dictionary mapping doc_id strings to paper_id integers
    """
    cur = conn.cursor()
    # A producer's original doc_id may be an alternate archive path after two
    # shards independently encounter the same PMID or PMCID. Canonical IDs win.
    aliases = ""
    if cur.execute("SELECT 1 FROM sqlite_master WHERE name='paper_doc_aliases'").fetchone():
        aliases = "SELECT doc_id,paper_id FROM paper_doc_aliases UNION ALL "
    cur.execute(aliases + """
        SELECT f.path, f.paper_id FROM files f JOIN papers p ON p.id=f.paper_id WHERE f.path<>p.doc_id
        UNION ALL SELECT doc_id, id FROM papers
    """)
    return dict(cur)


def preload_chunk_id_map(conn: sqlite3.Connection) -> dict[tuple[int, int], int]:
    """Preload (paper_id, ord) → chunk_id mapping for O(1) lookups.
    
    Used during segment ingestion to quickly map paper/chunk ordinals
    to database primary keys without repeated queries.
    
    Args:
        conn: Database connection
    
    Returns:
        Dictionary mapping (paper_id, ord) tuples to chunk_id integers
    """
    cur = conn.cursor()
    cur.execute("SELECT paper_id, ord, id FROM chunks")
    return {(row[0], row[1]): row[2] for row in cur.fetchall()}


# ---------------------------------------------------------------------------
# Chunk to Paper Resolution
# ---------------------------------------------------------------------------


def chunk_ids_to_paper_ids(
    conn: sqlite3.Connection,
    chunk_ids: list[int],
) -> dict[int, int]:
    """Resolve chunk_id → paper_id mapping for a given set of chunk IDs.
    
    Batched to avoid SQLite variable limits (max ~999 params per query).
    
    Args:
        conn: Database connection
        chunk_ids: List of chunk IDs to resolve
    
    Returns:
        Dictionary mapping chunk_id to paper_id
    """
    if not chunk_ids:
        return {}
    
    result = {}
    cur = conn.cursor()
    
    # Batch in chunks of 500 to stay under SQLite limit
    batch_size = 500
    for i in range(0, len(chunk_ids), batch_size):
        batch = chunk_ids[i:i + batch_size]
        placeholders = ",".join("?" * len(batch))
        cur.execute(
            f"SELECT id, paper_id FROM chunks WHERE id IN ({placeholders})",
            batch,
        )
        for row in cur.fetchall():
            result[row[0]] = row[1]
    
    return result
