# litkit/segments/ingest.py
"""Segment ingestion into FAISS indices for litkit.

This module handles the consumer side of the producer-consumer workflow:
- Loads embedding segments written by producer nodes
- Resolves doc_ids to database IDs using preloaded maps
- Adds vectors to FAISS indices with deduplication
- Supports atomic file claiming to prevent race conditions
"""

from __future__ import annotations

from collections import Counter

from litkit.db.schema import paper_embedding_input

import os
import sqlite3
import sys
import time
from contextlib import nullcontext
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING

import faiss
import numpy as np

from litkit.db.indexing import mark_in_index
from litkit.db.queries import preload_paper_id_map, preload_chunk_id_map
from litkit.segments.discovery import iter_segment_files, segment_order
from litkit.segments.writer import text_digest
from litkit.index.dedup import add_with_ids_dedup
from litkit.index.io import faiss_save, faiss_save_force
from litkit.index.ids import copy_hnsw_without_ids, make_id_selector, safe_remove_ids
from litkit.index.introspection import faiss_present_ids, kind_and_core

if TYPE_CHECKING:
    from litkit.config.paths import WorkspacePaths




def _eprint(msg: str = "", *, end: str = "\n") -> None:
    """Print to stderr with flush."""
    sys.stderr.write(msg + end)
    try:
        sys.stderr.flush()
    except Exception:
        pass


@dataclass
class SegmentIngestConfig:
    """Configuration for segment ingestion."""
    
    segment_dir: Path
    save_every: int = 2  # Save FAISS index every N segments


def _glob_segment_files(outdir: Path, kind: str) -> list[Path]:
    """Find segment files matching both new and old naming patterns.
    
    Args:
        outdir: Directory to search
        kind: Either "papers" or "chunks"
    
    Returns:
        Sorted list of segment file paths (including .ingesting files)
    """
    # Finish earlier formats first. Current producer filenames contain a
    # fixed-width sequence within each shard that survives process restarts.
    return sorted(iter_segment_files(outdir, kind), key=lambda p: segment_order(p.name))


def _report_segment_error(errors: list[str] | None, path: Path, error: Exception) -> None:
    message = f"{path.name}: {type(error).__name__}: {error}"
    _eprint(f"[segments] ERROR ingesting {message}")
    if errors is not None:
        errors.append(message)


def _revised_inputs(conn, kind):
    """Only revised articles need a content check across producer shards."""
    if not conn.execute("SELECT 1 FROM sqlite_master WHERE name='merged_paper_revisions'").fetchone():
        return {}, {}
    fields = f"p.id, p.id, NULL, {paper_embedding_input(conn)}" if kind == "papers" else "c.id, p.id, c.ord, c.text"
    chunks = "" if kind == "papers" else "JOIN chunks c ON c.paper_id=p.id"
    rows = conn.execute(f"SELECT {fields} FROM merged_paper_revisions r "
                        f"JOIN papers p ON p.id=r.paper_id {chunks}")
    documents, numeric = {}, {}
    for row_id, paper_id, ordinal, text in rows:
        digest = text_digest(text)
        documents.setdefault(paper_id, {})[ordinal] = digest
        numeric[row_id] = digest
    return documents, numeric


def _read_segment(conn, path, kind, papers, chunks, revisions, numeric_ids):
    """Resolve IDs and accept vectors whose embedding input matches the current revision."""
    by_paper, by_id = revisions
    with np.load(path, mmap_mode="r", allow_pickle=True) as segment:
        fields = set(segment.files)
        if "kind" in fields and str(segment["kind"].item()).strip() != kind:
            raise ValueError(f"wrong segment kind for {kind} ingester")
        if kind == "papers" and {"doc_ids", "vecs"} <= fields:
            docs = [str(doc) for doc in segment["doc_ids"]]
            ids = [papers.get(doc) for doc in docs]
            expected = [by_paper[i].get(None, b"") if i in by_paper else None for i in ids]
        elif kind == "chunks" and {"paper_doc_ids", "ords", "vecs"} <= fields:
            keys = [(papers.get(str(doc)), int(ordinal)) for doc, ordinal in
                    zip(segment["paper_doc_ids"], segment["ords"], strict=True)]
            ids = [chunks.get(key) for key in keys]
            expected = [by_paper[i].get(ordinal, b"") if i in by_paper else None for i, ordinal in keys]
        elif "ids" in fields and {"vecs", "emb"} & fields:
            # Numeric legacy segments must still resolve to live main-database rows.
            if not numeric_ids:
                numeric_ids.update(row[0] for row in conn.execute(f"SELECT id FROM {kind}"))
            raw = segment["ids"].astype(np.int64)
            ids = [i if i in numeric_ids else None for i in raw]
            expected = [by_id.get(i) for i in raw]
        else:
            raise ValueError(f"Segment missing required keys: {segment.files}")
        vectors = np.ascontiguousarray(segment["vecs" if "vecs" in fields else "emb"], dtype=np.float32)
        if "text_hashes" in fields:
            hashes = segment["text_hashes"]
            if hashes.dtype != np.dtype("V32") or hashes.shape != (len(ids),):
                raise ValueError("Invalid embedding text hashes in segment")
        else:
            hashes = [None] * len(ids)
        if vectors.ndim != 2 or len(vectors) != len(ids):
            raise ValueError("Segment vector shape does not match its IDs")
        resolved = {}
        unresolved = unverified = 0
        for position, (row_id, current, digest) in enumerate(zip(ids, expected, hashes, strict=True)):
            if current is not None and digest is None:
                unverified += 1
            elif current is not None and current != bytes(digest):
                pass  # Authenticated embedding for an older revision, including a deleted ordinal.
            elif row_id is None:
                unresolved += 1
            else:
                # Different producer document IDs can now name the same paper.
                # Only the final matching vector for a given index ID is needed.
                resolved[row_id] = position
        if unresolved or unverified:
            disposition = "unverified" if unverified else "unresolved"
            _eprint(f"[segments] {path.name}: {unresolved} unresolved IDs, "
                    f"{unverified} vectors without evidence for the current text. Preserving the input file.")
        else:
            disposition = None
        return np.fromiter(resolved, dtype=np.int64), vectors[list(resolved.values())], disposition


def _finish_segment(path, disposition):
    if disposition:
        path.replace(path.with_suffix(f".{disposition}.{time.time_ns()}"))
    else:
        os.remove(path)


def remove_obsolete_vectors(conn, index, path, faiss_lock, db_lock, lock_factory, table):
    if not conn.execute("SELECT 1 FROM sqlite_master WHERE name=?", (table,)).fetchone():
        return
    ids = [row[0] for row in conn.execute(f"SELECT id FROM {table}")]
    if ids:
        with lock_factory(faiss_lock):
            if kind_and_core(index)[0] == "hnsw":
                copy_hnsw_without_ids(faiss.clone_index(index), index, set(ids))
            else:
                safe_remove_ids(index, make_id_selector(ids))
            faiss_save_force(index, path)
        with lock_factory(db_lock) if db_lock else nullcontext(), conn:
            conn.executemany(f"DELETE FROM {table} WHERE id=?", ((i,) for i in ids))


def mark_duplicate_paper_vectors(conn, index):
    """A legacy graph can contain both the old and current input under one label."""
    if not isinstance(index, faiss.IndexIDMap2):
        return False
    counts = Counter(map(int, faiss.vector_to_array(index.id_map)))
    duplicates = [(i,) for i, count in counts.items() if count > 1]
    if not duplicates:
        return False
    conn.execute("CREATE TABLE IF NOT EXISTS merged_paper_revisions (paper_id INTEGER PRIMARY KEY)")
    conn.executemany("INSERT OR IGNORE INTO merged_paper_revisions VALUES (?)", duplicates)
    conn.executemany("UPDATE papers SET in_index=0 WHERE id=?", duplicates)
    return True


def retire_stale_vectors(conn, index, kind, index_path, faiss_lock, db_lock, lock_factory):
    """Remove the vectors of revised rows that wait for a new one, in one pass per index.

    A merge sets in_index=0 on a paper or passage whose embedding input changed, and
    keeps its ID. Its old vector must not keep answering queries under the new text,
    also when the new vector's segment is missing or cannot be verified. Removing them
    all at once rebuilds an HNSW graph once per consume, not once per segment.
    """
    if not index.ntotal or not conn.execute(
        "SELECT 1 FROM sqlite_master WHERE name='merged_paper_revisions'"
    ).fetchone():
        return index
    # Only merges revise rows in place. A writer's own row at in_index=0 can have a
    # current vector that its throttled save has not yet covered.
    key = "id" if kind == "papers" else "paper_id"
    waiting = np.fromiter((row[0] for row in conn.execute(
        f"SELECT id FROM {kind} WHERE in_index=0 AND {key} IN (SELECT paper_id FROM merged_paper_revisions)"
    )), dtype=np.int64)
    if not waiting.size:
        return index
    with lock_factory(faiss_lock):
        if not isinstance(index, faiss.IndexIDMap2):
            index = faiss.IndexIDMap2(index)
        stale = waiting[np.isin(waiting, faiss.vector_to_array(index.id_map))]
        if not stale.size:
            return index
        _eprint(f"[segments] Removing {stale.size} {kind} vectors whose text has changed")
        if kind_and_core(index)[0] == "hnsw":
            replacement = faiss.clone_index(index)
            copy_hnsw_without_ids(index, replacement, set(stale.tolist()))
            index = replacement
        else:
            safe_remove_ids(index, make_id_selector(stale))
        faiss_save_force(index, index_path)
    return index


def _ingest_segments(conn, index, kind, candidates, paper_map, chunk_map, index_path,
                     faiss_lock, db_lock, lock_factory, save_every, errors):
    """Keep claims in batch order until their vectors and SQLite marks are durable."""
    revisions = _revised_inputs(conn, kind)
    numeric_ids = set()
    hnsw_ids = None
    if kind_and_core(index)[0] == "hnsw":
        hnsw_ids = faiss_present_ids(index) or set()
    pending = []
    added_total = 0

    def finish_saved():
        with lock_factory(db_lock) if db_lock else nullcontext(), conn:
            cur = conn.cursor()
            for _, _, ids in pending:
                mark_in_index(cur, kind, ids.tolist())
        for path, disposition, _ in pending:
            _finish_segment(path, disposition)
        pending.clear()

    for count, path in enumerate(candidates, 1):
        claimed = path if path.name.endswith(".ingesting") else path.with_suffix(".npz.ingesting")
        if claimed != path:
            try:
                os.replace(path, claimed)
            except FileNotFoundError:
                continue
            except OSError as error:
                _report_segment_error(errors, path, error)
                break
        try:
            ids, vectors, disposition = _read_segment(conn, claimed, kind, paper_map, chunk_map,
                                                       revisions, numeric_ids)
        except Exception as error:
            if claimed != path:
                os.replace(claimed, path)
            _report_segment_error(errors, path, error)
            # A later segment may revise the same ID. Finish this prefix before retry.
            break
        if not ids.size:
            _finish_segment(claimed, disposition)
            continue

        with lock_factory(faiss_lock):
            was_empty = index.ntotal == 0
            if not isinstance(index, faiss.IndexIDMap2):
                index = faiss.IndexIDMap2(index)
            new_ids, new_vectors = ids, vectors
            if hnsw_ids is not None:
                # retire_stale_vectors removed every vector waiting for replacement.
                # An ID still present has a vector for its current text already.
                fresh = np.fromiter((i not in hnsw_ids for i in ids.tolist()), dtype=bool, count=len(ids))
                new_ids, new_vectors = ids[fresh], vectors[fresh]
            added, ids_added = add_with_ids_dedup(
                index, new_ids, new_vectors, skip_dedup=hnsw_ids is not None
            ) if new_ids.size else (0, new_ids)
            if hnsw_ids is not None:
                hnsw_ids.update(ids_added)
            pending.append((claimed, disposition, ids))
            added_total += added
            save = faiss_save_force if was_empty else faiss_save
            saved = save(index, index_path)
            if not saved and count % max(1, int(save_every)) == 0:
                saved = faiss_save(index, index_path)
        if saved:
            finish_saved()

    if pending:
        with lock_factory(faiss_lock):
            faiss_save_force(index, index_path)
        finish_saved()
    return index, added_total


def ingest_paper_segments(
    conn: sqlite3.Connection,
    paper_index: faiss.Index,
    outdir: Path,
    faiss_lock_path: Path,
    paper_index_path: Path,
    db_lock_path: Path | None = None,
    *,
    save_every: int = 2,
    paper_id_map: dict[str, int] | None = None,
    errors: list[str] | None = None,
    FileLock: type | None = None,
) -> tuple[faiss.Index, int]:
    """Save finalized paper vectors and return the index and number added."""
    if FileLock is None:
        from litkit.concurrent.locking import FileLock as _FileLock
        FileLock = partial(_FileLock, db_lock_path=db_lock_path, faiss_lock_path=faiss_lock_path)
    remove_obsolete_vectors(conn, paper_index, paper_index_path, faiss_lock_path, db_lock_path, FileLock, "obsolete_paper_vectors")
    with FileLock(db_lock_path) if db_lock_path else nullcontext():
        if mark_duplicate_paper_vectors(conn, paper_index):
            conn.commit()
    paper_index = retire_stale_vectors(conn, paper_index, "papers", paper_index_path, faiss_lock_path,
                                       db_lock_path, FileLock)
    candidates = _glob_segment_files(Path(outdir), "papers")
    if not candidates:
        return paper_index, 0
    if paper_id_map is None:
        paper_id_map = preload_paper_id_map(conn)
    if not paper_id_map:
        _eprint("[segments] No papers to resolve. Merge producer databases before ingestion.")
        return paper_index, 0
    return _ingest_segments(conn, paper_index, "papers", candidates, paper_id_map, None,
                            paper_index_path, faiss_lock_path, db_lock_path, FileLock, save_every, errors)


def ingest_chunk_segments(
    conn: sqlite3.Connection,
    chunk_index: faiss.Index,
    outdir: Path,
    faiss_lock_path: Path,
    chunk_index_path: Path,
    db_lock_path: Path | None = None,
    *,
    save_every: int = 2,
    paper_id_map: dict[str, int] | None = None,
    chunk_id_map: dict[tuple[int, int], int] | None = None,
    errors: list[str] | None = None,
    FileLock: type | None = None,
) -> tuple[faiss.Index, int]:
    """Remove retired passages, save finalized chunk vectors and return the index and number added."""
    if FileLock is None:
        from litkit.concurrent.locking import FileLock as _FileLock
        FileLock = partial(_FileLock, db_lock_path=db_lock_path, faiss_lock_path=faiss_lock_path)
    outdir = Path(outdir)
    chunk_index = retire_stale_vectors(conn, chunk_index, "chunks", chunk_index_path, faiss_lock_path,
                                       db_lock_path, FileLock)
    if not outdir.exists():
        return chunk_index, 0
    remove_obsolete_vectors(conn, chunk_index, chunk_index_path, faiss_lock_path, db_lock_path, FileLock, "obsolete_chunk_vectors")
    if not isinstance(chunk_index, faiss.IndexIDMap2):
        chunk_index = faiss.IndexIDMap2(chunk_index)
    candidates = _glob_segment_files(outdir, "chunks")
    if not candidates:
        return chunk_index, 0
    if paper_id_map is None:
        paper_id_map = preload_paper_id_map(conn)
    if chunk_id_map is None:
        chunk_id_map = preload_chunk_id_map(conn)
    if not paper_id_map or not chunk_id_map:
        _eprint("[segments] No passages to resolve. Merge producer databases before ingestion.")
        return chunk_index, 0
    return _ingest_segments(conn, chunk_index, "chunks", candidates, paper_id_map, chunk_id_map,
                            chunk_index_path, faiss_lock_path, db_lock_path, FileLock, save_every, errors)
