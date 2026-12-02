# litkit/index/ids.py
"""FAISS ID selector and removal utilities for litkit."""

from __future__ import annotations

import sys
from typing import Any

import faiss
import numpy as np

from litkit.index.constants import INDEX_KIND_HNSW


def _eprint(msg: str = "", *, end: str = "\n") -> None:
    """Print to stderr with flush."""
    sys.stderr.write(msg + end)
    try:
        sys.stderr.flush()
    except Exception:
        pass


def make_id_selector(ids_like: list[int] | np.ndarray) -> Any:
    """Create a FAISS IDSelector for the given IDs.

    Uses IDSelectorBatch, a hash set behind a Bloom filter, as FAISS's own
    remove_ids(ndarray) does. IDSelectorArray tests membership by scanning the
    whole ID array, and remove_ids() runs that test once per stored vector, so
    removing k IDs from N vectors cost O(N * k) (#14). The exception: an IVF
    index with a hashtable direct map accepts only IDSelectorArray, and FAISS's
    remove_ids(ndarray) switches to it there. litkit never sets one.

    Args:
        ids_like: List or array of integer IDs

    Returns:
        FAISS IDSelectorBatch over a copy of the IDs
    """
    return faiss.IDSelectorBatch(np.asarray(ids_like, dtype="int64"))


def safe_remove_ids(index: faiss.Index, sel: Any) -> int:
    """Best-effort removal of IDs from a FAISS index.
    
    Works with IDMap2/FLAT/IVF indices. HNSW indices don't support
    removal, so this is a silent no-op for them.
    
    Args:
        index: FAISS index
        sel: ID selector from make_id_selector(), or numpy array
    
    Returns:
        Number of IDs removed (0 if removal not supported)
    """
    # Import here to avoid circular dependency
    from litkit.index.introspection import kind_and_core
    
    # Check index type - HNSW doesn't support removal, skip silently
    kind, _ = kind_and_core(index)
    if kind == INDEX_KIND_HNSW:
        return 0  # No-op, no warning - HNSW doesn't support ID removal
    
    # Handle raw array fallback (when no IDSelector available)
    if isinstance(sel, np.ndarray):
        # Try remove_ids with array directly (some FAISS versions support it)
        try:
            return index.remove_ids(sel)
        except (TypeError, AttributeError, RuntimeError):
            return 0
    
    # Standard path with IDSelector
    try:
        return index.remove_ids(sel)
    except (TypeError, AttributeError, RuntimeError) as e:
        # Some index types don't support removal (unexpected)
        _eprint(f"[faiss] remove_ids not supported: {e}")
        return 0
