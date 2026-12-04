# src/litkit/retrieval/__init__.py
"""Retrieval module for litkit.

This module provides the two-stage RAG retrieval pipeline and progressive
retrieval APIs (ADR 0006):
- Stage 1: Paper shortlisting via SPECTER2 + HNSW
- Stage 2: Chunk retrieval via SBERT + lexical boost
- Progressive APIs: search_papers, search_passages, get_chunk_context, get_paper

FAISS-backed symbols (`shortlist_papers`, `search_chunks_constrained`, `get_chunks`,
`faiss_search`, `temporary_search_params`) are loaded lazily via `__getattr__` so
pure-SQLite progressive retrieval paths do not pull in faiss or numpy.
"""

from __future__ import annotations

from litkit.db.normalization import register_search_normalizer
from litkit.retrieval.evidence import StaleHandleError
from litkit.retrieval.helpers import (
    avg_chunks_for_papers,
    escape_like,
    normalize_for_search_py,
    query_terms,
    sqlite_norm_expr,
)
from litkit.retrieval.lexical import (
    LexicalBackend,
    LexicalConfig,
    LexicalResult,
    SqliteLexicalBackend,
    find_rare_terms,
    lexical_search,
    merge_lexical_and_ann,
)
from litkit.retrieval.progressive import (
    VALID_PAPER_MODES,
    VALID_PASSAGE_MODES,
    AmbiguousIdentifierError,
    build_chunks_fts,
    extract_exact_terms,
    format_citation_handle,
    format_paper_handle,
    get_chunk_context,
    get_paper,
    search_papers,
    search_passages,
)

_LAZY_FAISS_EXPORTS = {
    "shortlist_papers": ("litkit.retrieval.stages", "shortlist_papers"),
    "search_chunks_constrained": ("litkit.retrieval.stages", "search_chunks_constrained"),
    "get_chunks": ("litkit.retrieval.stages", "get_chunks"),
    "faiss_search": ("litkit.retrieval.search", "faiss_search"),
    "temporary_search_params": ("litkit.retrieval.search", "temporary_search_params"),
}


def __getattr__(name: str):
    target = _LAZY_FAISS_EXPORTS.get(name)
    if target is not None:
        mod_name, attr_name = target
        import importlib

        mod = importlib.import_module(mod_name)
        value = getattr(mod, attr_name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    # Main retrieval functions
    "shortlist_papers",
    "search_chunks_constrained",
    "get_chunks",
    # Progressive retrieval APIs (ADR 0006)
    "AmbiguousIdentifierError",
    "StaleHandleError",
    "VALID_PAPER_MODES",
    "VALID_PASSAGE_MODES",
    "build_chunks_fts",
    "extract_exact_terms",
    "format_citation_handle",
    "format_paper_handle",
    "search_papers",
    "search_passages",
    "get_chunk_context",
    "get_paper",
    # Helpers
    "query_terms",
    "sqlite_norm_expr",
    "escape_like",
    "normalize_for_search_py",
    "register_search_normalizer",
    "avg_chunks_for_papers",
    # FAISS search
    "faiss_search",
    "temporary_search_params",
    # Lexical
    "LexicalConfig",
    "LexicalResult",
    "LexicalBackend",
    "SqliteLexicalBackend",
    "find_rare_terms",
    "lexical_search",
    "merge_lexical_and_ann",
]
