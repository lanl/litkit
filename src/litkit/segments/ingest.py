# litkit/segments/ingest.py
"""Segment ingestion into FAISS indices for litkit.

This module handles the consumer side of the producer-consumer workflow:
- Loads embedding segments written by producer nodes
- Resolves doc_ids to database IDs using preloaded maps
- Adds vectors to FAISS indices with deduplication
- Supports atomic file claiming to prevent race conditions
"""

from __future__ import annotations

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

from litkit.db.indexing import flush_pending_marks, mark_in_index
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


def mark_saved_segments(conn: sqlite3.Connection, table: str, batches: list[np.ndarray]) -> None:
    """Mark IDs from this index's throttled batches once a save covers them."""
    with conn:
        cur = conn.cursor()
        for ids in batches:
            mark_in_index(cur, table, ids.tolist())
    batches.clear()


def _report_segment_error(errors: list[str] | None, path: Path, error: Exception) -> None:
    message = f"{path.name}: {type(error).__name__}: {error}"
    _eprint(f"[segments] ERROR ingesting {message}")
    if errors is not None:
        errors.append(message)


def _revised_inputs(conn, kind):
    """Only revised articles need a content check across producer shards."""
    if not conn.execute("SELECT 1 FROM sqlite_master WHERE name='merged_paper_revisions'").fetchone():
        return {}, {}
    fields = "p.id, p.doc_id, NULL, p.embedding_text" if kind == "papers" else "c.id, p.doc_id, c.ord, c.text"
    chunks = "" if kind == "papers" else "JOIN chunks c ON c.paper_id=p.id"
    rows = conn.execute(f"SELECT {fields} FROM merged_paper_revisions r "
                        f"JOIN papers p ON p.id=r.paper_id {chunks}")
    documents, numeric = {}, {}
    for row_id, doc, ordinal, text in rows:
        digest = text_digest(text)
        documents.setdefault(doc, {})[ordinal] = digest
        numeric[row_id] = digest
    return documents, numeric


def _read_segment(conn, path, kind, papers, chunks, revisions, numeric_ids):
    """Resolve IDs and accept vectors whose embedding input matches the current revision."""
    by_doc, by_id = revisions
    with np.load(path, mmap_mode="r", allow_pickle=True) as segment:
        fields = set(segment.files)
        if "kind" in fields and str(segment["kind"].item()).strip() != kind:
            raise ValueError(f"wrong segment kind for {kind} ingester")
        if kind == "papers" and {"doc_ids", "vecs"} <= fields:
            docs = [str(doc) for doc in segment["doc_ids"]]
            ids = [papers.get(doc) for doc in docs]
            expected = [by_doc[doc].get(None, b"") if doc in by_doc else None for doc in docs]
        elif kind == "chunks" and {"paper_doc_ids", "ords", "vecs"} <= fields:
            keys = [(str(doc), int(ordinal)) for doc, ordinal in
                    zip(segment["paper_doc_ids"], segment["ords"], strict=True)]
            ids = [chunks.get((papers.get(doc), ordinal)) for doc, ordinal in keys]
            expected = [by_doc[doc].get(ordinal, b"") if doc in by_doc else None for doc, ordinal in keys]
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
        keep, resolved = [], []
        unresolved = unverified = 0
        for row_id, current, digest in zip(ids, expected, hashes, strict=True):
            if current is not None and digest is None:
                unverified += 1
            elif current is not None and current != bytes(digest):
                pass  # Authenticated embedding for an older revision, including a deleted ordinal.
            elif row_id is None:
                unresolved += 1
            else:
                resolved.append(row_id)
                keep.append(True)
                continue
            keep.append(False)
        if unresolved or unverified:
            disposition = "unverified" if unverified else "unresolved"
            _eprint(f"[segments] {path.name}: {unresolved} unresolved IDs, "
                    f"{unverified} vectors without evidence for the current text. Preserving the input file.")
        else:
            disposition = None
        return np.asarray(resolved, dtype=np.int64), vectors[np.asarray(keep, dtype=bool)], disposition


def _finish_segment(path, disposition):
    if disposition:
        path.replace(path.with_suffix(f".{disposition}.{time.time_ns()}"))
    else:
        path.unlink()


def remove_obsolete_chunks(conn, index, path, faiss_lock, db_lock, lock_factory):
    if not conn.execute("SELECT 1 FROM sqlite_master WHERE name='obsolete_chunk_vectors'").fetchone():
        return
    ids = [row[0] for row in conn.execute("SELECT id FROM obsolete_chunk_vectors")]
    if ids:
        with lock_factory(faiss_lock):
            safe_remove_ids(index, make_id_selector(ids))
            faiss_save_force(index, path)
        with lock_factory(db_lock) if db_lock else nullcontext(), conn:
            conn.executemany("DELETE FROM obsolete_chunk_vectors WHERE id=?", ((i,) for i in ids))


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
    unsaved_ids: list[np.ndarray] | None = None,
    errors: list[str] | None = None,
    FileLock: type | None = None,
) -> tuple[faiss.Index, int]:
    """Ingest paper embedding segments from producer nodes.
    
    Segments contain doc_ids (globally unique file paths) and embeddings.
    At ingestion time, we resolve doc_id → paper_id using the merged main DB.
    
    Uses atomic file claiming (.ingesting rename) to prevent race conditions
    between multiple consumers.
    
    Args:
        conn: SQLite connection to main database
        paper_index: FAISS index for papers (may be wrapped in IndexIDMap2 if needed)
        outdir: Directory containing segment files
        faiss_lock_path: Path to FAISS lock file
        paper_index_path: Path to save the paper index
        db_lock_path: Path to DB lock file (optional, for commit locking)
        save_every: Save index every N segment files
        paper_id_map: Optional preloaded doc_id → paper_id mapping for O(1) lookups.
                      If None, will be loaded once at start.
        unsaved_ids: Receives ID batches still awaiting the caller's final forced save.
        errors: Receives failures that stopped this pass, so callers can save the prefix before exiting.
        FileLock: File lock class to use (pass from caller to avoid circular import)
    
    Returns:
        (paper_index, added_count): The (possibly wrapped) index and number of vectors added.
        Caller should rebind their index reference to the returned value.
    """
    # Lazy import if not provided
    if FileLock is None:
        from litkit.concurrent.locking import FileLock as _FileLock
        FileLock = partial(_FileLock, db_lock_path=db_lock_path, faiss_lock_path=faiss_lock_path)
    
    outdir = Path(outdir)
    if not outdir.exists():
        return paper_index, 0
    
    cand = _glob_segment_files(outdir, "papers")
    if not cand:
        return paper_index, 0
    
    # Preload paper_id_map once if not provided (O(1) lookups vs O(N) queries)
    if paper_id_map is None:
        paper_id_map = preload_paper_id_map(conn)
        _eprint(f"[segments] preloaded {len(paper_id_map)} paper ID mappings")
    
    # SAFETY CHECK: Refuse to ingest if DB has no paper mappings
    # This catches the common error of running segment ingestion before shard DB merge
    if not paper_id_map:
        _eprint("[segments] ERROR: paper_id_map is empty. "
                "Have shard databases been merged? Aborting paper segment ingestion.")
        _eprint("[segments] HINT: Run --consume-only to merge DBs before ingesting segments, "
                "or ensure producers have completed and DB merge has run.")
        return paper_index, 0  # Safe exit, no data loss
    
    if unsaved_ids is None:
        unsaved_ids = []
    revised = _revised_inputs(conn, "papers")
    numeric_ids = set()
    hnsw_ids = None
    if kind_and_core(paper_index)[0] == "hnsw":
        hnsw_ids = faiss_present_ids(paper_index) or set()
    cur = conn.cursor()
    added_total = 0
    batch_counter = 0
    
    for p in cand:
        is_ingesting = p.name.endswith(".npz.ingesting")
        tmp = p if is_ingesting else p.with_suffix(p.suffix + ".ingesting")
        
        # Atomic claim: rename to .ingesting before reading
        if not is_ingesting:
            try:
                os.replace(p, tmp)
            except FileNotFoundError:
                continue  # Another process claimed it
            except OSError as e:
                _report_segment_error(errors, p, e)
                break
        
        try:
            ids, X, disposition = _read_segment(conn, tmp, "papers", paper_id_map, None, revised, numeric_ids)

            if ids.size == 0:
                _finish_segment(tmp, disposition)
                continue
            
            # Ensure IDMap2 wrapper for external ID tracking
            if not isinstance(paper_index, faiss.IndexIDMap2):
                paper_index = faiss.IndexIDMap2(paper_index)
            
            prior_ntotal = int(getattr(paper_index, "ntotal", 0) or 0)
            added, ids_added, saved = 0, [], False
            
            with FileLock(faiss_lock_path):
                target = paper_index
                if hnsw_ids is not None:
                    replacing = hnsw_ids.intersection(ids)
                    if replacing:
                        target = faiss.clone_index(paper_index)
                        copy_hnsw_without_ids(paper_index, target, replacing)
                # add_with_ids_dedup handles removal internally - no explicit safe_remove_ids needed
                added, ids_added = add_with_ids_dedup(target, ids, X)
                if added:
                    # Force save on first vectors, throttled save otherwise
                    saved = faiss_save_force(target, paper_index_path) if prior_ntotal == 0 \
                            else faiss_save(target, paper_index_path)
                    paper_index = target
                    if hnsw_ids is not None:
                        hnsw_ids.update(ids_added)
            
            if added:
                unsaved_ids.append(ids_added)
                if saved:
                    with FileLock(db_lock_path) if db_lock_path else nullcontext():
                        mark_saved_segments(conn, "papers", unsaved_ids)

            added_total += int(added or 0)
            batch_counter += 1
            _finish_segment(tmp, disposition)
            
            # Periodic save
            if (batch_counter % max(1, int(save_every))) == 0:
                with FileLock(faiss_lock_path):
                    saved_now = faiss_save(paper_index, paper_index_path)
                if saved_now:
                    with FileLock(db_lock_path) if db_lock_path else nullcontext():
                        flush_pending_marks(cur)
                        mark_saved_segments(conn, "papers", unsaved_ids)

        except Exception as e:
            # On error, rename file back so it can be retried next run
            if not is_ingesting:
                try:
                    os.replace(tmp, p)
                except Exception:
                    pass
            _report_segment_error(errors, p, e)
            # A later segment may revise these same IDs. Preserve their order
            # for retry and let the caller save any successful prefix.
            break
    
    return paper_index, added_total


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
    unsaved_ids: list[np.ndarray] | None = None,
    errors: list[str] | None = None,
    FileLock: type | None = None,
) -> tuple[faiss.Index, int]:
    """Ingest chunk embedding segments from producer nodes.
    
    Segments contain (paper_doc_id, ord) pairs and embeddings.
    At ingestion time, we resolve (paper_doc_id, ord) → chunk_id using the merged main DB.
    
    Uses atomic file claiming (.ingesting rename) to prevent race conditions.
    
    Safe file-handling:
      - rename "<file>.npz" -> "<file>.npz.ingesting" before reading (atomic)
      - if already ".npz.ingesting", read in place
      - on success, delete the .ingesting file
      - on failure, rename back so it can be retried next run

    Args:
        conn: SQLite connection to main database
        chunk_index: FAISS index for chunks (may be wrapped in IndexIDMap2 if needed)
        outdir: Directory containing segment files
        faiss_lock_path: Path to FAISS lock file
        chunk_index_path: Path to save the chunk index
        db_lock_path: Path to DB lock file (optional, for commit locking)
        save_every: Save index every N segment files
        paper_id_map: Optional preloaded doc_id → paper_id mapping for O(1) lookups.
                      If None, will be loaded once at start.
        chunk_id_map: Optional preloaded (paper_id, ord) → chunk_id mapping for O(1) lookups.
                      If None, will be loaded once at start.
        unsaved_ids: Receives ID batches still awaiting the caller's final forced save.
        errors: Receives failures that stopped this pass, so callers can save the prefix before exiting.
        FileLock: File lock class to use (pass from caller to avoid circular import)

    Returns:
        (chunk_index, added_count): The (possibly wrapped) index and number of vectors added.
        Caller should rebind their index reference to the returned value.
    """
    # Lazy import if not provided
    if FileLock is None:
        from litkit.concurrent.locking import FileLock as _FileLock
        FileLock = partial(_FileLock, db_lock_path=db_lock_path, faiss_lock_path=faiss_lock_path)
    
    outdir = Path(outdir)
    if not outdir.exists():
        return chunk_index, 0

    remove_obsolete_chunks(conn, chunk_index, chunk_index_path, faiss_lock_path, db_lock_path, FileLock)
    
    # Ensure external ID mapping is present for robust remove and add
    if not isinstance(chunk_index, faiss.IndexIDMap2):
        chunk_index = faiss.IndexIDMap2(chunk_index)
    
    cand = _glob_segment_files(outdir, "chunks")
    if not cand:
        return chunk_index, 0
    
    # Preload ID maps once if not provided (O(1) lookups vs O(N) queries)
    if paper_id_map is None:
        paper_id_map = preload_paper_id_map(conn)
        _eprint(f"[segments] preloaded {len(paper_id_map)} paper ID mappings")
    if chunk_id_map is None:
        chunk_id_map = preload_chunk_id_map(conn)
        _eprint(f"[segments] preloaded {len(chunk_id_map)} chunk ID mappings")
    
    # SAFETY CHECK: Refuse to ingest if DB has no mappings
    # This catches the common error of running segment ingestion before shard DB merge
    if not paper_id_map or not chunk_id_map:
        _eprint("[segments] ERROR: paper_id_map or chunk_id_map is empty. "
                "Have shard databases been merged? Aborting chunk segment ingestion.")
        _eprint("[segments] HINT: Run --consume-only to merge DBs before ingesting segments, "
                "or ensure producers have completed and DB merge has run.")
        return chunk_index, 0  # Safe exit, no data loss
    
    if unsaved_ids is None:
        unsaved_ids = []
    revised = _revised_inputs(conn, "chunks")
    numeric_ids = set()
    cur = conn.cursor()
    added_total = 0
    batch_counter = 0
    
    for p in cand:
        # Normalize to a working path "tmp" that we always read from:
        is_ingesting = p.name.endswith(".npz.ingesting")
        tmp = p if is_ingesting else p.with_suffix(p.suffix + ".ingesting")
        
        if not is_ingesting:
            try:
                # Claim atomically; another writer may race us.
                os.replace(p, tmp)
            except FileNotFoundError:
                continue
            except OSError as e:
                _report_segment_error(errors, p, e)
                break
        
        try:
            ids, X, disposition = _read_segment(conn, tmp, "chunks", paper_id_map, chunk_id_map, revised, numeric_ids)

            if ids.size == 0:
                _finish_segment(tmp, disposition)
                continue
            
            prior_ntotal = int(getattr(chunk_index, "ntotal", 0) or 0)
            added, ids_added, saved = 0, [], False
            
            with FileLock(faiss_lock_path):
                # add_with_ids_dedup handles removal internally - no explicit safe_remove_ids needed
                added, ids_added = add_with_ids_dedup(chunk_index, ids, X)
                if added:
                    saved = faiss_save_force(chunk_index, chunk_index_path) if prior_ntotal == 0 \
                            else faiss_save(chunk_index, chunk_index_path)
            
            if added:
                unsaved_ids.append(ids_added)
                if saved:
                    with FileLock(db_lock_path) if db_lock_path else nullcontext():
                        mark_saved_segments(conn, "chunks", unsaved_ids)

            added_total += int(added)
            batch_counter += 1
            _finish_segment(tmp, disposition)
            
            # Periodic save
            if (batch_counter % max(1, int(save_every))) == 0:
                with FileLock(faiss_lock_path):
                    saved_now = faiss_save(chunk_index, chunk_index_path)
                if saved_now:
                    with FileLock(db_lock_path) if db_lock_path else nullcontext():
                        flush_pending_marks(cur)
                        mark_saved_segments(conn, "chunks", unsaved_ids)

        except Exception as e:
            # If we claimed it, put it back so another run can retry.
            if not is_ingesting:
                try:
                    os.replace(tmp, p)
                except Exception:
                    pass
            _report_segment_error(errors, p, e)
            break
    
    return chunk_index, added_total
