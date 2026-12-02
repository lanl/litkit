# litkit/segments/writer.py
"""Segment writers for embedding data in litkit.

Two-phase durability: segments are written to _pending.npz files first,
then atomically renamed to .npz on finalize(). This ensures:
- If chunk write fails after paper write: cleanup_pending() removes orphans
- Consumer only sees finalized (.npz) segments
- Crashed mid-write leaves only .pending files (cleaned up on restart)
"""

from __future__ import annotations

import hashlib
import os
import sys
import uuid
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from litkit.segments.constants import (
    PENDING_SUFFIX,
    DEFAULT_EMBED_SEGMENT_SIZE,
    DEFAULT_EMBED_SEGMENT_DTYPE,
    PAPER_SEGMENT_PREFIX,
    CHUNK_SEGMENT_PREFIX,
    SEGMENT_EXTENSION,
)

def _eprint(msg: str = "", *, end: str = "\n") -> None:
    """Print to stderr with flush."""
    sys.stderr.write(msg + end)
    try:
        sys.stderr.flush()
    except Exception:
        pass


def text_digest(text: str) -> bytes:
    return hashlib.sha256(text.encode("utf-8")).digest()


def _write_segment(path: Path, *, texts=None, **arrays: np.ndarray) -> None:
    """Close the writable handle before the pending file can be renamed."""
    if texts is not None:
        if len(texts) != len(arrays["vecs"]):
            raise ValueError("Segment texts and vectors must have the same length")
        arrays["text_hashes"] = np.array([text_digest(text) for text in texts], dtype="V32")
    try:
        with path.open("xb") as segment:
            np.savez_compressed(segment, **arrays)
            segment.flush()
            os.fsync(segment.fileno())
    except FileExistsError:
        raise
    except BaseException:
        path.unlink(missing_ok=True)
        raise


def finalized_name(pending: Path) -> str:
    suffix = PENDING_SUFFIX + SEGMENT_EXTENSION
    if not pending.name.endswith(suffix):
        raise ValueError(f"Invalid pending segment name: {pending.name}")
    return pending.name.removesuffix(suffix) + SEGMENT_EXTENSION


def _finalize_paths(paths: deque[Path]) -> int:
    count = len(paths)
    while paths:
        path = paths[0]
        target = path.with_name(finalized_name(path))
        if not path.exists():
            if target.is_file() or target.with_suffix(".npz.ingesting").is_file():
                paths.popleft()
                continue
            raise FileNotFoundError(path)
        try:
            path.replace(target)
        finally:
            # A signal or filesystem error can arrive after a successful rename.
            # The consumer may already have claimed and removed the final file.
            if not path.exists():
                paths.popleft()
    return count


def cleanup_orphan_pending_files(outdir: Path, kinds: list[str] | None = None) -> int:
    """Remove orphan _pending.npz files from a previous crashed run.
    
    Call this at producer startup to clean up incomplete segments.
    
    Args:
        outdir: Segment output directory
        kinds: List of prefixes to clean (default: ["papers", "chunks"])
    
    Returns:
        Number of pending files removed
    """
    if kinds is None:
        kinds = [PAPER_SEGMENT_PREFIX, CHUNK_SEGMENT_PREFIX]
    
    outdir = Path(outdir)
    if not outdir.exists():
        return 0
    
    removed = 0
    for kind in kinds:
        # Pattern: chunk_seg_*_pending.npz (PENDING_SUFFIX before extension)
        for p in outdir.glob(f"{kind}_*{PENDING_SUFFIX}{SEGMENT_EXTENSION}"):
            try:
                p.unlink()
                removed += 1
            except Exception:
                pass
    
    if removed:
        _eprint(f"[segment] Cleaned up {removed} orphan pending files")
    
    return removed


@dataclass
class SegmentWriterConfig:
    """Configuration for segment writers."""
    
    segment_dir: Path
    segment_size: int = DEFAULT_EMBED_SEGMENT_SIZE
    dtype: str = DEFAULT_EMBED_SEGMENT_DTYPE
    shard_id: int = 0


class SegmentWriter:
    """Writes paper embedding segments to disk with two-phase durability.
    
    Uses doc_id (globally unique file path) for identification.
    Buffers embeddings and flushes to disk when segment_size is reached.
    
    Two-phase write protocol:
    1. write() -> flushes to _pending.npz files (not visible to consumer)
    2. finalize() -> atomic rename .pending -> .npz (visible to consumer)
    
    If write fails, call cleanup_pending() to remove orphan .pending files.
    
    Segment file format (.npz):
    - doc_ids: array of document IDs (strings)
    - embeddings: array of embedding vectors (float16 or float32)
    """
    
    def __init__(
        self,
        outdir: Path,
        segment_size: int = DEFAULT_EMBED_SEGMENT_SIZE,
        dtype: str = DEFAULT_EMBED_SEGMENT_DTYPE,
        shard_id: int = 0,
        kind: str = "papers",
    ):
        """Initialize the segment writer.
        
        Args:
            outdir: Directory to write segment files
            segment_size: Number of embeddings per segment file
            dtype: Storage dtype ("fp16" or "fp32")
            shard_id: Shard identifier for file naming
            kind: Segment kind for file prefix (default: "papers")
        """
        self.outdir = Path(outdir)
        self.segment_size = segment_size
        self.dtype = dtype
        self.shard_id = shard_id
        self.kind = kind
        
        # Buffers
        self._doc_ids: list[str] = []
        self._embeddings: list[np.ndarray] = []
        self._segment_counter = 0
        
        # Pending files awaiting finalization
        self._pending_paths: deque[Path] = deque()
        
        # Ensure output directory exists
        self.outdir.mkdir(parents=True, exist_ok=True)
    
    @classmethod
    def from_config(cls, config: SegmentWriterConfig, kind: str = "papers") -> "SegmentWriter":
        """Create a SegmentWriter from a config dataclass."""
        return cls(
            outdir=config.segment_dir,
            segment_size=config.segment_size,
            dtype=config.dtype,
            shard_id=config.shard_id,
            kind=kind,
        )
    
    # add(), write(), flush() and finalize() buffer vectors for library callers. The build
    # does not use them: it stages each batch with stage() and BatchPublication.

    def add(self, doc_id: str, embedding: np.ndarray) -> None:
        """Add a paper embedding to the buffer.
        
        Args:
            doc_id: Unique document identifier
            embedding: Embedding vector
        """
        if len(self._doc_ids) + 1 >= self.segment_size:
            self.write(doc_ids=[doc_id], vecs=embedding.reshape(1, -1))
        else:
            self._doc_ids.append(doc_id)
            self._embeddings.append(embedding)

    def write(self, *, doc_ids: list[str], vecs: np.ndarray) -> Path | None:
        """Batch write: add multiple embeddings and flush.
        
        Writes to .pending file (call finalize() after commit to make visible).
        
        Args:
            doc_ids: List of document IDs
            vecs: Embedding matrix (n_docs x dim)
        
        Returns:
            Path to the written .pending segment file, or None if empty
        """
        if len(doc_ids) != len(vecs):
            raise ValueError("Segment identifiers and vectors must have the same length")
        if len(doc_ids) == 0:
            return None
        
        vecs = np.asarray(vecs).reshape(len(doc_ids), -1)
        if self._doc_ids:
            doc_ids = [*self._doc_ids, *doc_ids]
            vecs = np.vstack([*self._embeddings, vecs])
        return self._write_batch(doc_ids, vecs)

    def flush(self) -> Path | None:
        """Flush buffered embeddings to a .pending file.
        
        The file is NOT visible to consumers until finalize() is called.
        
        Returns:
            Path to the written .pending segment file, or None if buffer was empty
        """
        if not self._doc_ids:
            return None
        
        return self._write_batch(self._doc_ids, np.vstack(self._embeddings))

    def _write_batch(self, doc_ids, vecs) -> Path:
        path = self.stage(self.outdir, doc_ids=doc_ids, vecs=vecs)
        self._pending_paths.append(path)

        # Clear buffers
        self._doc_ids.clear()
        self._embeddings.clear()
        
        return path

    def stage(
        self, directory: Path, *, doc_ids: list[str], vecs: np.ndarray, sequence: int | None = None,
        texts: list[str] | None = None,
    ) -> Path:
        """Write a complete batch to a pending file owned by the caller."""
        if len(doc_ids) != len(vecs):
            raise ValueError("Segment identifiers and vectors must have the same length")
        prefix = PAPER_SEGMENT_PREFIX if self.kind == "papers" else self.kind
        order = self._segment_counter if sequence is None else f"b{sequence:020d}"
        seg_id = f"{self.shard_id}_{order}_{uuid.uuid4().hex}"
        path = directory / f"{prefix}_{seg_id}{PENDING_SUFFIX}{SEGMENT_EXTENSION}"
        _write_segment(
            path,
            doc_ids=np.asarray(doc_ids, dtype=object),
            texts=texts,
            vecs=np.asarray(vecs, dtype="float16" if self.dtype == "fp16" else "float32"),
            kind=np.array(self.kind),
        )
        self._segment_counter += 1
        return path

    def finalize(self) -> int:
        """Publish pending files. On failure the remaining paths can be retried."""
        return _finalize_paths(self._pending_paths)

    def cleanup_pending(self) -> int:
        """Remove all pending files (for rollback scenarios).
        
        Call this if chunk write fails after paper write succeeded,
        to avoid orphan paper segments.
        
        Returns:
            Number of .pending files removed
        """
        removed = 0
        for pending_path in self._pending_paths:
            try:
                if pending_path.exists():
                    pending_path.unlink()
                    removed += 1
            except Exception:
                pass
        
        if removed:
            _eprint(f"[segment] Cleaned up {removed} {self.kind} pending file(s)")
        
        self._pending_paths.clear()
        return removed
    
    @property
    def pending_count(self) -> int:
        """Number of pending (not yet finalized) segment files."""
        return len(self._pending_paths)
    
    def close(self) -> None:
        """Flush any remaining data and close the writer.
        
        NOTE: Does NOT call finalize(). Caller must explicitly finalize()
        after DB commit to make segments visible.
        """
        self.flush()
    
    def __enter__(self) -> "SegmentWriter":
        return self
    
    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()


class ChunkSegmentWriter:
    """Writes chunk embedding segments to disk with two-phase durability.
    
    Uses (paper_doc_id, ord) for identification.
    Buffers embeddings and flushes to disk when segment_size is reached.
    
    Two-phase write protocol:
    1. write() -> flushes to _pending.npz files (not visible to consumer)
    2. finalize() -> atomic rename .pending -> .npz (visible to consumer)
    
    If write fails, call cleanup_pending() to remove orphan .pending files.
    
    Segment file format (.npz):
    - paper_doc_ids: array of document IDs (strings)
    - ords: array of chunk ordinals (int32)
    - vecs: array of embedding vectors (float16 or float32)
    """
    
    def __init__(
        self,
        outdir: Path,
        segment_size: int = DEFAULT_EMBED_SEGMENT_SIZE,
        dtype: str = DEFAULT_EMBED_SEGMENT_DTYPE,
        shard_id: int = 0,
    ):
        """Initialize the chunk segment writer.
        
        Args:
            outdir: Directory to write segment files
            segment_size: Number of embeddings per segment file
            dtype: Storage dtype ("fp16" or "fp32")
            shard_id: Shard identifier for file naming
        """
        self.outdir = Path(outdir)
        self.segment_size = segment_size
        self.dtype = dtype
        self.shard_id = shard_id
        
        # Buffers
        self._doc_ids: list[str] = []
        self._ords: list[int] = []
        self._embeddings: list[np.ndarray] = []
        self._segment_counter = 0
        
        # Pending files awaiting finalization
        self._pending_paths: deque[Path] = deque()
        
        # Ensure output directory exists
        self.outdir.mkdir(parents=True, exist_ok=True)
    
    @classmethod
    def from_config(cls, config: SegmentWriterConfig) -> "ChunkSegmentWriter":
        """Create a ChunkSegmentWriter from a config dataclass."""
        return cls(
            outdir=config.segment_dir,
            segment_size=config.segment_size,
            dtype=config.dtype,
            shard_id=config.shard_id,
        )
    
    def add(self, doc_id: str, ord_: int, embedding: np.ndarray) -> None:
        """Add a chunk embedding to the buffer.
        
        Args:
            doc_id: Parent document identifier
            ord_: Chunk ordinal within the document
            embedding: Embedding vector
        """
        if len(self._doc_ids) + 1 >= self.segment_size:
            self.write(paper_doc_ids=[doc_id], ords=[ord_], vecs=embedding.reshape(1, -1))
        else:
            self._doc_ids.append(doc_id)
            self._ords.append(ord_)
            self._embeddings.append(embedding)

    def write(
        self, *, paper_doc_ids: list[str], ords: list[int], vecs: np.ndarray
    ) -> Path | None:
        """Batch write: add multiple chunk embeddings and flush.
        
        Writes to .pending file (call finalize() after commit to make visible).
        
        Args:
            paper_doc_ids: List of parent document IDs
            ords: List of chunk ordinals
            vecs: Embedding matrix (n_chunks x dim)
        
        Returns:
            Path to the written .pending segment file, or None if empty
        """
        if len(paper_doc_ids) != len(vecs) or len(ords) != len(vecs):
            raise ValueError("Segment identifiers and vectors must have the same length")
        if len(paper_doc_ids) == 0:
            return None
        
        vecs = np.asarray(vecs).reshape(len(paper_doc_ids), -1)
        if self._doc_ids:
            paper_doc_ids = [*self._doc_ids, *paper_doc_ids]
            ords = [*self._ords, *ords]
            vecs = np.vstack([*self._embeddings, vecs])
        return self._write_batch(paper_doc_ids, ords, vecs)

    def flush(self) -> Path | None:
        """Flush buffered embeddings to a .pending file.
        
        The file is NOT visible to consumers until finalize() is called.
        
        Returns:
            Path to the written .pending segment file, or None if buffer was empty
        """
        if not self._doc_ids:
            return None
        
        return self._write_batch(self._doc_ids, self._ords, np.vstack(self._embeddings))

    def _write_batch(self, paper_doc_ids, ords, vecs) -> Path:
        path = self.stage(self.outdir, paper_doc_ids=paper_doc_ids, ords=ords, vecs=vecs)
        self._pending_paths.append(path)

        # Clear buffers
        self._doc_ids.clear()
        self._ords.clear()
        self._embeddings.clear()
        
        return path

    def stage(
        self, directory: Path, *, paper_doc_ids: list[str], ords: list[int], vecs: np.ndarray,
        sequence: int | None = None, texts: list[str] | None = None,
    ) -> Path:
        """Write a complete batch to a pending file owned by the caller."""
        if len(paper_doc_ids) != len(vecs) or len(ords) != len(vecs):
            raise ValueError("Segment identifiers and vectors must have the same length")
        prefix = CHUNK_SEGMENT_PREFIX
        order = self._segment_counter if sequence is None else f"b{sequence:020d}"
        seg_id = f"{self.shard_id}_{order}_{uuid.uuid4().hex}"
        path = directory / f"{prefix}_{seg_id}{PENDING_SUFFIX}{SEGMENT_EXTENSION}"
        _write_segment(
            path,
            paper_doc_ids=np.asarray(paper_doc_ids, dtype=object),
            texts=texts,
            ords=np.asarray(ords, dtype="int32"),
            vecs=np.asarray(vecs, dtype="float16" if self.dtype == "fp16" else "float32"),
            kind=np.array("chunks"),
        )
        self._segment_counter += 1
        return path

    def finalize(self) -> int:
        """Publish pending files. On failure the remaining paths can be retried."""
        return _finalize_paths(self._pending_paths)

    def cleanup_pending(self) -> int:
        """Remove all pending files (for rollback scenarios).
        
        Call this if write fails, to avoid orphan segments.
        
        Returns:
            Number of .pending files removed
        """
        removed = 0
        for pending_path in self._pending_paths:
            try:
                if pending_path.exists():
                    pending_path.unlink()
                    removed += 1
            except Exception:
                pass
        
        if removed:
            _eprint(f"[segment] Cleaned up {removed} chunk pending file(s)")
        
        self._pending_paths.clear()
        return removed
    
    @property
    def pending_count(self) -> int:
        """Number of pending (not yet finalized) segment files."""
        return len(self._pending_paths)
    
    def close(self) -> None:
        """Flush any remaining data and close the writer.
        
        NOTE: Does NOT call finalize(). Caller must explicitly finalize()
        after DB commit to make segments visible.
        """
        self.flush()
    
    def __enter__(self) -> "ChunkSegmentWriter":
        return self
    
    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()
