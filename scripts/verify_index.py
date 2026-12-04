#!/usr/bin/env python3
"""Check a LitKit workspace for integrity problems, without changing anything.

Opens the SQLite database read-only and loads the two FAISS indexes, then
reports:

- vectors whose ID appears more than once in an index (duplicate vectors);
- vectors whose ID has no database row (orphan vectors);
- database rows marked as indexed that have no vector (missing vectors);
- chunks that share a paper and ordinal (duplicate chunks);
- chunks whose paper does not exist (orphan chunks);
- papers that share a DOI (possibly one article stored twice);
- chunk vectors recorded as obsolete but not yet removed.

Needs only numpy and faiss, so it runs in LitKit's environment. Run it on a
compute or interactive node for large indexes: loading them needs memory.

Exit status: 0 when no problem is found, 1 when problems are found, 2 when the
workspace cannot be checked.

Examples:
    python verify_index.py /path/to/workspace
    python verify_index.py /path/to/workspace --json > report.json
    python verify_index.py /path/to/workspace --skip-chunks   # papers only
"""

from __future__ import annotations

import argparse
import json
import shutil
import sqlite3
import sys
import time
from collections.abc import Iterator
from contextlib import ExitStack, closing, contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import numpy as np

SAMPLE = 5
BATCH = 1_000_000


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", file=sys.stderr, flush=True)


def file_revision(path: Path) -> tuple[int, int, int, int, int] | None:
    try:
        info = path.stat()
    except FileNotFoundError:
        return None
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


@contextmanager
def open_db(path: Path, immutable: bool) -> Iterator[sqlite3.Connection]:
    path = path.resolve()
    wal = path.with_name(path.name + "-wal")
    journal = path.with_name(path.name + "-journal")
    inputs = (path, wal, journal)
    before = tuple(file_revision(p) for p in inputs)
    with path.open("rb") as stream:
        wal_mode = stream.read(20)[18:20] == b"\x02\x02"
    has_wal = wal.is_file() and wal.stat().st_size > 0
    try:
        with journal.open("rb") as stream:
            has_journal = any(stream.read(8))  # A completed PERSIST journal has a zeroed header.
    except FileNotFoundError:
        has_journal = False
    if immutable:
        # Immutable SQLite readers skip both WAL replay and rollback recovery.
        if has_wal:
            raise ValueError(f"Nonempty {wal.name}; rerun without --immutable")
        if has_journal:
            raise ValueError(
                f"Rollback journal {journal.name} may need recovery; rerun without --immutable"
            )

    with ExitStack() as stack:
        if not immutable and (wal_mode or has_wal):
            # Even mode=ro can create or update WAL/SHM files. Let SQLite build
            # its own SHM beside a private copy and see the committed WAL frames.
            if has_journal:
                raise ValueError("Found both WAL mode and a rollback journal; retry after recovery")
            staged = (
                Path(stack.enter_context(TemporaryDirectory(prefix="litkit-verify-"))) / "index.db"
            )
            shutil.copyfile(path, staged)
            if has_wal:
                shutil.copyfile(wal, staged.with_name(staged.name + "-wal"))
            if before != tuple(file_revision(p) for p in inputs):
                raise ValueError("SQLite files changed while copying; retry when the index is idle")
            path = staged
        uri = path.as_uri()
        if not uri.startswith("file:///"):
            # SQLite expects an empty URI authority for Windows UNC paths.
            uri = "file:////" + uri.removeprefix("file://")
        uri += "?mode=ro" + ("&immutable=1" if immutable else "")
        conn = stack.enter_context(closing(sqlite3.connect(uri, uri=True)))
        conn.execute("PRAGMA query_only = ON")
        conn.execute("BEGIN")
        yield conn


def columns(conn: sqlite3.Connection, table: str) -> set[str]:
    return {row[1] for row in conn.execute(f"PRAGMA table_info({table})")}


def has_table(conn: sqlite3.Connection, table: str) -> bool:
    row = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (table,)
    ).fetchone()
    return row is not None


def read_ids(conn: sqlite3.Connection, table: str) -> tuple[np.ndarray, np.ndarray | None]:
    """Return sorted row IDs, and the IDs flagged in_index=1 when that column exists."""
    flagged = "in_index" in columns(conn, table)
    query = f"SELECT id{', in_index' if flagged else ''} FROM {table}"
    ids: list[np.ndarray] = []
    marks: list[np.ndarray] = []
    cursor = conn.execute(query)
    while rows := cursor.fetchmany(BATCH):
        block = np.asarray(rows, dtype=np.int64).reshape(len(rows), -1)
        ids.append(block[:, 0])
        if flagged:
            marks.append(block[:, 1])
    all_ids = np.concatenate(ids) if ids else np.empty(0, dtype=np.int64)
    order = np.argsort(all_ids, kind="stable")
    all_ids = all_ids[order]
    indexed = None
    if flagged:
        all_marks = np.concatenate(marks)[order] if marks else np.empty(0, dtype=np.int64)
        indexed = all_ids[all_marks == 1]
    return all_ids, indexed


def load_faiss_ids(path: Path, mmap: bool) -> tuple[np.ndarray, dict[str, Any]]:
    import faiss

    flags = faiss.IO_FLAG_MMAP | faiss.IO_FLAG_READ_ONLY if mmap else 0
    index = faiss.read_index(str(path), flags) if flags else faiss.read_index(str(path))
    info: dict[str, Any] = {
        "ntotal": int(index.ntotal),
        "dimension": int(index.d),
        "type": type(index).__name__,
    }
    id_map = None
    current = index
    for _ in range(4):
        if isinstance(current, faiss.IndexIDMap2) or isinstance(current, faiss.IndexIDMap):
            id_map = faiss.vector_to_array(current.id_map).astype(np.int64)
            info["inner_type"] = type(faiss.downcast_index(current.index)).__name__
            break
        inner = getattr(current, "index", None)
        if inner is None or inner is current:
            break
        current = inner
    if id_map is None:
        raise ValueError(f"{path} has no ID map; LitKit indexes are wrapped in IndexIDMap2")
    info["id_map_length"] = int(id_map.size)
    return id_map, info


def compare(
    label: str, vector_ids: np.ndarray, db_ids: np.ndarray, indexed: np.ndarray | None
) -> dict[str, Any]:
    unique, counts = np.unique(vector_ids, return_counts=True)
    repeated = unique[counts > 1]
    orphans = np.setdiff1d(unique, db_ids, assume_unique=True)
    missing = np.setdiff1d(indexed, unique, assume_unique=True) if indexed is not None else None
    result: dict[str, Any] = {
        "vectors": int(vector_ids.size),
        "distinct_vector_ids": int(unique.size),
        "database_rows": int(db_ids.size),
        "duplicate_vector_ids": int(repeated.size),
        "extra_vectors_from_duplicates": int(vector_ids.size - unique.size),
        "duplicate_vector_id_sample": repeated[:SAMPLE].tolist(),
        "orphan_vectors": int(orphans.size),
        "orphan_vector_sample": orphans[:SAMPLE].tolist(),
    }
    if missing is not None:
        result["rows_marked_indexed"] = int(indexed.size)
        result["indexed_rows_without_vector"] = int(missing.size)
        result["indexed_rows_without_vector_sample"] = missing[:SAMPLE].tolist()
    log(
        f"{label}: {result['vectors']:,} vectors, {result['database_rows']:,} rows, "
        f"{result['duplicate_vector_ids']:,} duplicated IDs, {result['orphan_vectors']:,} orphans"
    )
    return result


def describe_papers(conn: sqlite3.Connection, ids: list[int]) -> list[dict[str, Any]]:
    out = []
    for pid in ids:
        row = conn.execute(
            "SELECT id, doc_id, pmcid, pmid, title FROM papers WHERE id=?", (pid,)
        ).fetchone()
        if row:
            out.append(dict(zip(("id", "doc_id", "pmcid", "pmid", "title"), row, strict=True)))
    return out


def describe_chunks(conn: sqlite3.Connection, ids: list[int]) -> list[dict[str, Any]]:
    out = []
    for cid in ids:
        row = conn.execute(
            "SELECT c.id, c.paper_id, c.ord, p.pmcid, p.doc_id FROM chunks c "
            "LEFT JOIN papers p ON p.id=c.paper_id WHERE c.id=?",
            (cid,),
        ).fetchone()
        if row:
            out.append(dict(zip(("id", "paper_id", "ord", "pmcid", "doc_id"), row, strict=True)))
    return out


def database_checks(conn: sqlite3.Connection, skip_chunks: bool) -> dict[str, Any]:
    result: dict[str, Any] = {}
    paper_cols = columns(conn, "papers")
    if "doi" in paper_cols:
        log("papers sharing a DOI")
        rows = conn.execute(
            "SELECT lower(doi), COUNT(*) FROM papers WHERE doi IS NOT NULL AND doi<>'' "
            "GROUP BY lower(doi) HAVING COUNT(*)>1"
        ).fetchall()
        result["dois_shared_by_several_papers"] = len(rows)
        result["shared_doi_sample"] = [{"doi": d, "papers": n} for d, n in rows[:SAMPLE]]
    if not skip_chunks:
        log("chunks sharing a paper and ordinal (scans the chunks index; can take minutes)")
        rows = conn.execute(
            "SELECT paper_id, ord, COUNT(*) FROM chunks GROUP BY paper_id, ord HAVING COUNT(*)>1"
        ).fetchall()
        result["duplicate_chunk_positions"] = len(rows)
        result["extra_chunks_from_duplicates"] = int(sum(n - 1 for _, _, n in rows))
        result["duplicate_chunk_sample"] = [
            {"paper_id": p, "ord": o, "copies": n} for p, o, n in rows[:SAMPLE]
        ]
        log("chunks whose paper is missing")
        result["orphan_chunks"] = conn.execute(
            "SELECT COUNT(*) FROM chunks c WHERE NOT EXISTS (SELECT 1 FROM papers p WHERE p.id=c.paper_id)"
        ).fetchone()[0]
        if has_table(conn, "obsolete_chunk_vectors"):
            result["obsolete_chunk_vectors_pending"] = conn.execute(
                "SELECT COUNT(*) FROM obsolete_chunk_vectors"
            ).fetchone()[0]
    return result


def problems(report: dict[str, Any]) -> list[str]:
    found = []
    for name in ("papers", "chunks"):
        part = report.get(name) or {}
        for key in ("duplicate_vector_ids", "orphan_vectors", "indexed_rows_without_vector"):
            if part.get(key):
                found.append(f"{name}: {key.replace('_', ' ')} = {part[key]:,}")
    db = report.get("database", {})
    for key in (
        "duplicate_chunk_positions",
        "orphan_chunks",
        "dois_shared_by_several_papers",
        "obsolete_chunk_vectors_pending",
    ):
        if db.get(key):
            found.append(f"database: {key.replace('_', ' ')} = {db[key]:,}")
    return found


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "workspace", type=Path, help="LitKit workspace (contains sqlite/ and indices/)"
    )
    parser.add_argument(
        "--db", type=Path, help="SQLite file (default: WORKSPACE/sqlite/litkit.sqlite3)"
    )
    parser.add_argument("--papers-index", type=Path, help="default: WORKSPACE/indices/papers.faiss")
    parser.add_argument("--chunks-index", type=Path, help="default: WORKSPACE/indices/chunks.faiss")
    parser.add_argument(
        "--skip-chunks", action="store_true", help="check papers only (fast, little memory)"
    )
    parser.add_argument(
        "--mmap", action="store_true", help="memory-map FAISS files where the index type allows it"
    )
    parser.add_argument(
        "--immutable",
        action="store_true",
        help="read a checkpointed, inactive database directly without locking or copying",
    )
    parser.add_argument(
        "--json", action="store_true", help="print the full report as JSON on stdout"
    )
    args = parser.parse_args()

    db_path = args.db or args.workspace / "sqlite" / "litkit.sqlite3"
    papers_path = args.papers_index or args.workspace / "indices" / "papers.faiss"
    chunks_path = args.chunks_index or args.workspace / "indices" / "chunks.faiss"
    required = [db_path, papers_path] + ([] if args.skip_chunks else [chunks_path])
    absent = [str(p) for p in required if not p.exists()]
    if absent:
        print(f"Not found: {', '.join(absent)}", file=sys.stderr)
        return 2

    started = time.time()
    try:
        with open_db(db_path, args.immutable) as conn:
            report: dict[str, Any] = {
                "workspace": str(args.workspace),
                "database_file": str(db_path),
            }

            log("reading paper IDs")
            paper_ids, papers_indexed = read_ids(conn, "papers")
            log(f"loading {papers_path}")
            paper_vectors, report["papers_index"] = load_faiss_ids(papers_path, args.mmap)
            report["papers"] = compare("papers", paper_vectors, paper_ids, papers_indexed)
            report["papers"]["duplicate_examples"] = describe_papers(
                conn, report["papers"]["duplicate_vector_id_sample"]
            )
            del paper_vectors, paper_ids, papers_indexed

            if not args.skip_chunks:
                log("reading chunk IDs")
                chunk_ids, chunks_indexed = read_ids(conn, "chunks")
                log(f"loading {chunks_path}")
                chunk_vectors, report["chunks_index"] = load_faiss_ids(chunks_path, args.mmap)
                report["chunks"] = compare("chunks", chunk_vectors, chunk_ids, chunks_indexed)
                report["chunks"]["duplicate_examples"] = describe_chunks(
                    conn, report["chunks"]["duplicate_vector_id_sample"]
                )
                del chunk_vectors, chunk_ids, chunks_indexed

            report["database"] = database_checks(conn, args.skip_chunks)
    except (sqlite3.Error, OSError, RuntimeError, ValueError) as exc:
        print(f"Could not check the workspace: {exc}", file=sys.stderr)
        return 2

    report["problems"] = problems(report)
    report["seconds"] = round(time.time() - started, 1)
    if args.json:
        json.dump(report, sys.stdout, indent=2)
        print()
    else:
        print(f"Workspace: {args.workspace}  ({report['seconds']} s)")
        for name in ("papers", "chunks"):
            part = report.get(name)
            if part:
                print(
                    f"  {name}: {part['vectors']:,} vectors for {part['database_rows']:,} rows; "
                    f"{part['duplicate_vector_ids']:,} IDs with more than one vector; "
                    f"{part['orphan_vectors']:,} vectors without a row"
                    + (
                        f"; {part['indexed_rows_without_vector']:,} indexed rows without a vector"
                        if "indexed_rows_without_vector" in part
                        else ""
                    )
                )
        if report["problems"]:
            print("Problems found:")
            for line in report["problems"]:
                print(f"  - {line}")
            print("Run with --json for examples of each.")
        else:
            print("No problems found.")
    return 1 if report["problems"] else 0


if __name__ == "__main__":
    sys.exit(main())
