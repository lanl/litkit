# litkit/segments/metadata.py
"""Build metadata management for segment directories."""

from __future__ import annotations

import json
import sqlite3
import sys
from contextlib import nullcontext
from itertools import chain
from pathlib import Path

from litkit.db.handoff import completed_checkpoint, readable_database
from litkit.db.publication import read_publication
from litkit.db.schema import get_stage1_mode
from litkit.segments.constants import BUILD_META_FILENAME
from litkit.segments.discovery import is_pending_segment, iter_segment_files, iter_shard_segment_files


def _eprint(msg: str = "", *, end: str = "\n") -> None:
    """Print to stderr with flush."""
    sys.stderr.write(msg + end)
    try:
        sys.stderr.flush()
    except Exception:
        pass


def has_segment_files(seg_dir: Path) -> bool:
    """Whether the consumer has any segments to ingest or finish."""
    return any(path for kind in ("papers", "chunks") for path in iter_segment_files(Path(seg_dir), kind))


def verify_legacy_shard(
    conn: sqlite3.Connection, shard_id: int, paper_dir: Path, chunk_dir: Path,
    *, merged_db: sqlite3.Connection | None = None, before_rebuild: bool = False,
) -> None:
    """Account for old producer rows, including rows committed before the first checkpoint."""
    if not before_rebuild and completed_checkpoint(conn):
        return
    if not conn.execute("SELECT 1 FROM files LIMIT 1").fetchone():
        return
    journal = read_publication(conn)
    if not before_rebuild and journal and journal.tar is not None:
        # The first verified modern batch has committed but still needs its
        # two staged outputs. Publication recovery checks their recorded roots.
        return

    import numpy as np

    message = (
        f"Cannot verify the embeddings for legacy producer shard {shard_id}. "
        "Use its original segment directory. If the producer was interrupted, "
        "rebuild from the original archives in a fresh workspace."
    )
    if before_rebuild:
        message = (
            f"Retained shard {shard_id} still depends on vectors in the current indices. "
            "Finish the previous --consume-only run to merge and detach it, or rebuild in a fresh workspace."
        )
    # Old files carry only (doc_id, ord). They cannot identify which text was
    # embedded after a replacement deleted chunk rows or an alias reused an ordinal.
    replaced = conn.execute("SELECT MAX(id) > COUNT(*) FROM chunks").fetchone()[0]
    different_texts = conn.execute(
        "SELECT 1 FROM chunks GROUP BY paper_id, ord HAVING MIN(text) <> MAX(text) LIMIT 1"
    ).fetchone()
    stage1_disabled = get_stage1_mode(conn) == "none"
    kinds = [
        ("chunks", chunk_dir, "chunk_seg", "SELECT c.id, p.doc_id, c.ord FROM chunks c "
         "JOIN papers p ON p.id=c.paper_id WHERE c.in_index=0 OR ?"),
    ]
    if not stage1_disabled:
        kinds.insert(0, ("papers", paper_dir, "paper_seg", "SELECT id, doc_id FROM papers WHERE in_index=0 OR ?"))
    for kind, directory, prefix, query in kinds:
        if any(is_pending_segment(path.name) and path.is_file()
               for path in directory.glob(f"{prefix}_{shard_id}_*")):
            raise RuntimeError(message)
        # Healthy completed shards can be upgraded. The old checkpoint alone
        # cannot distinguish a completed archive from a batch whose files were deleted.
        ready_keys = set()
        for path in iter_shard_segment_files(directory, kind, shard_id):
            if replaced or different_texts:
                if before_rebuild:
                    raise RuntimeError(message)
                raise RuntimeError(f"Legacy segment files do not identify the stored revision. {message}")
            with np.load(path, allow_pickle=True) as segment:
                if "vecs" not in segment.files and "emb" not in segment.files:
                    continue
                if kind == "papers" and "doc_ids" in segment.files:
                    ready_keys.update((str(doc),) for doc in segment["doc_ids"])
                elif kind == "chunks" and {"paper_doc_ids", "ords"} <= set(segment.files):
                    ready_keys.update(zip(segment["paper_doc_ids"], segment["ords"], strict=True))
                elif "ids" in segment.files:
                    # The consumer interprets these IDs in the main database.
                    # A shard-local integer can refer to a different main row.
                    raise RuntimeError(f"{path.name} has only numeric IDs and cannot verify a shard merge. {message}")
        missing = (row for row in conn.execute(query, (before_rebuild,)) if tuple(row[1:]) not in ready_keys)
        first = next(missing, None)
        if first is None:
            continue
        if before_rebuild:
            raise RuntimeError(message)
        # A retained shard may have already been merged and its segments
        # consumed. Verify the indexed content before accepting that history.
        target = nullcontext(merged_db)
        if merged_db is None:
            source_path = Path(conn.execute("PRAGMA database_list").fetchone()[2])
            main_path = source_path.with_name("litkit.sqlite3") if source_path.name else None
            if main_path is None or not main_path.is_file() or main_path == source_path:
                raise RuntimeError(message)
            target = readable_database(main_path)
        with target as main:
            for row in chain([first], missing):
                if kind == "papers":
                    expected = conn.execute("SELECT title, abstract FROM papers WHERE id=?", (row[0],)).fetchone()
                    saved = main.execute("SELECT title, abstract FROM papers WHERE doc_id=? AND in_index=1", row[1:])
                else:
                    expected = conn.execute("SELECT text FROM chunks WHERE id=?", (row[0],)).fetchone()
                    saved = main.execute("SELECT c.text FROM chunks c JOIN papers p ON p.id=c.paper_id "
                                         "WHERE p.doc_id=? AND c.ord=? AND c.in_index=1", row[1:])
                if tuple(expected) not in (tuple(values) for values in saved):
                    raise RuntimeError(message)


def write_build_meta(
    seg_dir: Path,
    num_shards: int,
    manifest_path: str | None = None,
    *,
    mode: str = "single",
) -> None:
    """Write build metadata to segment directory.
    
    This metadata is used for shard consistency checking to ensure
    resume operations use the same configuration as the original build.
    
    Args:
        seg_dir: Segment directory
        num_shards: Number of producer shards
        manifest_path: Path to manifest file (optional)
        mode: Build mode ("single" or "multi")
    """
    seg_dir = Path(seg_dir)
    seg_dir.mkdir(parents=True, exist_ok=True)
    
    meta = {
        "num_shards": num_shards,
        "mode": mode,
    }
    if manifest_path:
        meta["manifest"] = manifest_path
    
    meta_path = seg_dir / BUILD_META_FILENAME
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)
    
    _eprint(f"[meta] Wrote build metadata: {meta}")


def read_build_meta(seg_dir: Path) -> dict | None:
    """Read build metadata from segment directory.
    
    Args:
        seg_dir: Segment directory
    
    Returns:
        Metadata dictionary, or None if not found
    """
    meta_path = Path(seg_dir) / BUILD_META_FILENAME
    
    if not meta_path.exists():
        return None
    
    try:
        with open(meta_path) as f:
            return json.load(f)
    except (json.JSONDecodeError, OSError) as e:
        _eprint(f"[meta] WARNING: Failed to read build metadata: {e}")
        return None


def validate_shard_consistency(
    seg_dir: Path,
    current_num_shards: int,
    *,
    current_mode: str = "single",
    sqlite_dir: Path | None = None,
) -> dict:
    """Validate shard config and handle resharding if detected.
    
    When shard count changes (resharding), we WARN and clear old checkpoints
    rather than ERROR. The DB-based already_processed() provides fallback
    resume capability.
    
    Args:
        seg_dir: Segment directory
        current_num_shards: Number of shards for this run
        current_mode: Build mode for this run ("single" or "multi")
        sqlite_dir: SQLite directory for clearing shard checkpoints
    
    Returns:
        dict with keys:
          - "status": "fresh" | "resume" | "reshard"
          - "previous_shards": int | None
          - "checkpoints_cleared": int (only if resharding)
    
    Raises:
        ValueError: If mode changes (single↔multi) - this is not supported
    """
    seg_dir = Path(seg_dir)
    meta = read_build_meta(seg_dir)
    has_segs = has_segment_files(seg_dir)
    
    if meta is None and not has_segs:
        # Fresh start - nothing to validate
        return {"status": "fresh", "previous_shards": None}
    
    if meta is None and has_segs:
        # Orphan segments without metadata - warn but continue
        _eprint(
            "[meta] WARNING: Segment files exist without build_meta.json. "
            "Cannot validate shard consistency."
        )
        return {"status": "resume", "previous_shards": None}
    
    # Validate against existing metadata
    assert meta is not None  # Narrowing for mypy (handled above)
    existing_shards = meta.get("num_shards", 1)
    existing_mode = meta.get("mode", "single")
    
    # Mode changes are NOT supported (would corrupt data)
    if existing_mode != current_mode:
        raise ValueError(
            f"Build mode mismatch: existing build used '{existing_mode}' "
            f"mode, but current run specifies '{current_mode}'. "
            f"To start fresh, remove {seg_dir}."
        )
    
    # Shard count changes: WARN and clear checkpoints (DB provides resume)
    if existing_shards != current_num_shards:
        _eprint(
            f"[meta] WARNING: Shard count changed from {existing_shards} "
            f"to {current_num_shards}."
        )
        _eprint(
            "[meta] Checkpoints invalidated. Resume will use DB-based "
            "already_processed() checks (slower but correct)."
        )
        
        cleared = 0
        if sqlite_dir is not None:
            from litkit.segments.checkpoint import clear_shard_checkpoints
            cleared = clear_shard_checkpoints(sqlite_dir, existing_shards)
            if cleared:
                _eprint(f"[meta] Cleared {cleared} old checkpoint file(s).")
        
        # Update metadata to reflect new shard count
        write_build_meta(seg_dir, current_num_shards, mode=current_mode)
        
        return {
            "status": "reshard",
            "previous_shards": existing_shards,
            "checkpoints_cleared": cleared,
        }
    
    _eprint(
        f"[meta] Validated: resuming {existing_mode} build "
        f"with {existing_shards} shards"
    )
    return {"status": "resume", "previous_shards": existing_shards}
