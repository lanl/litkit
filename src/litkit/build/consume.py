# litkit/build/consume.py
"""Consumer-only mode for multi-node builds.

This module handles the consumer role in producer/consumer multi-node builds:
1. Poll for producer completion markers
2. Merge shard databases into main DB
3. Ingest embedding segments from producers
4. Save consolidated FAISS indices
"""

from __future__ import annotations

import time
from contextlib import ExitStack
from functools import partial
from pathlib import Path
from sqlite3 import Connection
from typing import TYPE_CHECKING, Callable

from litkit.db import flush_pending_marks, get_stage1_mode
from litkit.concurrent.locking import FileLock as ProducerFileLock
from litkit.db.sharding import drained_producers, merge_drained_shards
from litkit.index import faiss_load
from litkit.segments import (
    ConsumerCoordinator,
    ingest_paper_segments,
    ingest_chunk_segments,
)
from litkit.segments.metadata import has_segment_files
from litkit.progress import eprint

if TYPE_CHECKING:
    import faiss


def run_consume_only_mode(
    conn: Connection,
    *,
    seg_dir: Path,
    num_shards: int,
    paper_index_path: Path,
    chunk_index_path: Path,
    faiss_lock_path: Path,
    db_lock_path: Path,
    FileLock: type,
    poll_interval: int = 30,
    timeout: int = 36000,
    progress_callback: Callable[[int, int], None] | None = None,
) -> bool:
    """Run consumer-only mode: wait for producers, merge DBs, ingest segments.
    
    This is the consumer role in multi-node builds. It:
    1. Waits for all producer completion markers
    2. Merges shard-specific SQLite DBs into the main DB
    3. Ingests paper/chunk embedding segments into FAISS
    4. Saves consolidated indices
    
    Args:
        conn: Connection to the main SQLite database
        seg_dir: Directory containing embedding segments and completion markers
        num_shards: Total number of producer shards to wait for
        paper_index_path: Path to the paper FAISS index
        chunk_index_path: Path to the chunk FAISS index
        faiss_lock_path: Path to FAISS lock file
        db_lock_path: Path to DB lock file
        FileLock: FileLock class for locking (injected to avoid circular imports)
        poll_interval: Seconds between polling for producer completion
        timeout: Maximum seconds to wait for producers
        progress_callback: Optional callback(complete, total) for progress updates
    
    Returns:
        True if consume completed successfully, False if timed out
    """
    def default_progress(complete: int, total: int) -> None:
        eprint(f"[consumer] Progress: {complete}/{total} producers complete")
    
    cb = progress_callback or default_progress
    sqlite_dir = Path(conn.execute("PRAGMA database_list").fetchone()[2]).parent

    eprint("[consumer] Starting consume-only mode")
    
    # Load chunk index upfront; defer paper index load until after shard merge
    # in case an uninitialized main DB inherits stage1_mode='none' from shards.
    stage1_mode = get_stage1_mode(conn)
    paper_index = (
        faiss_load(paper_index_path)
        if stage1_mode != "none" and paper_index_path.exists()
        else None
    )
    chunk_index = faiss_load(chunk_index_path)
    
    # Create coordinator and wait for producers
    consumer_coordinator = ConsumerCoordinator(seg_dir, num_shards)
    
    eprint("[consumer] Waiting for producers to complete...")
    
    deadline = None if timeout is None else time.monotonic() + timeout
    with ExitStack() as owners:
        while True:
            try:
                owners.enter_context(drained_producers(sqlite_dir, partial(ProducerFileLock, blocking=False)))
            except BlockingIOError:
                # A live producer may still be copying its shard or replacing an old marker.
                complete = len(consumer_coordinator.completed_shards())
            else:
                complete = len(consumer_coordinator.completed_shards())
                if complete == num_shards:
                    cb(complete, num_shards)
                    break
                owners.close()

            cb(complete, num_shards)
            delay = poll_interval
            if deadline is not None:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    eprint("[consumer] TIMEOUT waiting for producers; aborting consume-only run.")
                    return False
                delay = min(delay, remaining)
            time.sleep(delay)

        eprint("[consumer] All producers have completed. Merging shard databases...")
        merge_stats = merge_drained_shards(conn, sqlite_dir, True, seg_dir)
        if merge_stats["shards"] > 0:
            eprint(
                f"[consumer] Merged {merge_stats['shards']} shard DB(s): "
                f"{merge_stats['papers']} papers, {merge_stats['chunks']} chunks, "
                f"{merge_stats['files']} files"
            )

        # NOW ingest segments - main DB has all data for doc_id resolution
        stage1_mode = get_stage1_mode(conn)
        eprint("[consumer] Ingesting embedding segments...")
        if stage1_mode == "none":
            p_added = 0
        else:
            if paper_index is None:
                paper_index = faiss_load(paper_index_path)
            paper_index, p_added = ingest_paper_segments(
                conn, paper_index, seg_dir, faiss_lock_path, paper_index_path, db_lock_path,
                FileLock=FileLock,
            )
        chunk_index, c_added = ingest_chunk_segments(
            conn, chunk_index, seg_dir, faiss_lock_path, chunk_index_path, db_lock_path,
            FileLock=FileLock,
        )
        eprint(f"[consumer] Ingested {p_added} paper vectors and {c_added} chunk vectors")

        with FileLock(db_lock_path), conn:
            flush_pending_marks(conn.cursor())

        if has_segment_files(seg_dir):
            raise RuntimeError("Segment ingestion stopped before completion. Retry the remaining segments.")
        checked_tables = ("chunks",) if stage1_mode == "none" else ("papers", "chunks")
        missing = {
            table: conn.execute(f"SELECT COUNT(*) FROM {table} WHERE in_index=0").fetchone()[0]
            for table in checked_tables
        }
        if any(missing.values()):
            # Their segments were missing or could not be verified against the current text.
            raise RuntimeError(
                f"{missing.get('papers', 0)} papers and {missing.get('chunks', 0)} passages have no vector for their "
                "current text. Run litkit --faiss-writer --reconcile-only to embed them."
            )
        consumer_coordinator.cleanup_done_files()
        eprint("[consumer] Consume-only mode completed")
        return True
