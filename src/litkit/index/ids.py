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
        FAISS IDSelectorBatch over a copy of the IDs, which it also keeps as
        ``_litkit_ids`` for _remove_mapped_ivf_ids
    """
    ids_arr = np.array(ids_like, dtype="int64")
    selector = faiss.IDSelectorBatch(ids_arr)
    # A selector only answers is_member(). The IVF removal path needs the IDs
    # themselves; without them it tests every stored ID in Python.
    selector._litkit_ids = ids_arr
    return selector


def _remove_mapped_ivf_ids(index, core, selector):
    """Copy surviving compressed codes and compact their internal labels together."""
    external = faiss.vector_to_array(index.id_map)
    requested = selector if isinstance(selector, np.ndarray) else getattr(selector, "_litkit_ids", None)
    if requested is None:
        removed = np.fromiter((selector.is_member(int(i)) for i in external), dtype=bool, count=len(external))
    else:
        removed = np.isin(external, requested)
    count = int(removed.sum())
    if not count:
        return 0

    # IndexIDMap2.remove_ids compacts id_map, but IVF keeps the old internal
    # labels in its inverted lists. Assemble a complete replacement before
    # touching the live index. Reusing PQ codes preserves survivor scores.
    keep = ~removed
    new_labels = np.cumsum(keep, dtype=np.int64) - 1
    lists = core.invlists
    compact = faiss.ArrayInvertedLists(core.nlist, core.code_size)
    seen = np.zeros(len(external), dtype=bool)
    for number in range(core.nlist):
        size = lists.list_size(number)
        if not size:
            continue
        labels_ptr = lists.get_ids(number)
        try:
            labels = faiss.rev_swig_ptr(labels_ptr, size).copy()
        finally:
            lists.release_ids(number, labels_ptr)
        if labels.min() < 0 or labels.max() >= len(external):
            raise ValueError("IVF labels do not match the saved ID map. Rebuild the index from its source data.")
        seen[labels] = True
        surviving = keep[labels]
        if surviving.any():
            ids = new_labels[labels[surviving]]
            codes_ptr = lists.get_codes(number)
            try:
                codes = faiss.rev_swig_ptr(codes_ptr, size * core.code_size).reshape(size, core.code_size)
                kept_codes = codes[surviving]
                compact.add_entries(number, len(ids), faiss.swig_ptr(ids), faiss.swig_ptr(kept_codes))
            finally:
                lists.release_codes(number, codes_ptr)
    if not seen.all() or int(compact.compute_ntotal()) != len(external) - count:
        raise ValueError("IVF labels do not match the saved ID map. Rebuild the index from its source data.")

    direct_map = core.direct_map.type
    core.set_direct_map_type(faiss.DirectMap.NoMap)
    core.replace_invlists(compact, True)
    compact.thisown = False  # The IVF index now owns the copied lists.
    core.ntotal = index.ntotal = len(external) - count
    faiss.copy_array_to_vector(external[keep], index.id_map)
    index.construct_rev_map()
    core.set_direct_map_type(direct_map)
    return count


def copy_hnsw_without_ids(source, target, replacing):
    """Rebuild a graph in the separate target index, omitting replaced nodes."""
    target.reset()
    old_ids = faiss.vector_to_array(source.id_map)
    core = faiss.downcast_index(source.index)
    for start in range(0, len(old_ids), 4096):
        batch = old_ids[start:start + 4096]
        keep = np.array([i not in replacing for i in batch], dtype=bool)
        if keep.any():
            vectors = core.reconstruct_n(start, len(batch))
            target.add_with_ids(vectors[keep], batch[keep])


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
    kind, core = kind_and_core(index)
    if kind == INDEX_KIND_HNSW:
        return 0  # No-op, no warning - HNSW doesn't support ID removal
    if isinstance(index, faiss.IndexIDMap2) and isinstance(core, faiss.IndexIVF):
        return _remove_mapped_ivf_ids(index, core, sel)
    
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
