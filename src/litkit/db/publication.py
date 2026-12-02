"""Read the SQLite journal for a producer or writer batch."""

from __future__ import annotations

import sqlite3
from contextlib import closing
from pathlib import Path
from typing import NamedTuple


class PublicationRecord(NamedTuple):
    token: str
    source_db: str
    paper_root: str
    chunk_root: str
    tar: str | None
    members: int | None
    paper: str | None
    chunk: str | None


def read_publication(conn: sqlite3.Connection) -> PublicationRecord | None:
    if not conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='ingest_publication'"
    ).fetchone():
        return None
    row = conn.execute(
        "SELECT token, source_db, paper_root, chunk_root, tar, members, paper, chunk FROM ingest_publication"
    ).fetchone()
    return PublicationRecord(*row) if row else None


def unpublished_shards(shards: list[Path], *, include_reservations: bool = False) -> list[Path]:
    """Find committed publications and, before a merge, journals needed for staging cleanup."""
    pending = []
    for shard in shards:
        uri = shard.resolve().as_uri()
        try:
            with closing(sqlite3.connect(uri + "?mode=ro", uri=True)) as conn:
                row = read_publication(conn)
        except sqlite3.OperationalError as error:
            if error.sqlite_errorcode & 0xFF != sqlite3.SQLITE_READONLY:
                raise
            # Inspecting a hot rollback journal requires SQLite to undo uncommitted pages.
            with closing(sqlite3.connect(uri + "?mode=rw", uri=True)) as conn:
                row = read_publication(conn)
        if row and (include_reservations or row.tar is not None):
            pending.append(shard)
    return pending
