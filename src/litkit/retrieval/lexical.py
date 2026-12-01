# src/litkit/retrieval/lexical.py
"""Lexical front-loading for RAG retrieval.

Lexical front-loading improves recall for queries containing:
- Technical terms with digits (e.g., "H1N1", "SARS-CoV-2", "IL-6")
- Hyphenated compound terms (e.g., "angiotensin-converting")
- All-uppercase acronyms (e.g., "HIV", "EGFR")
- Very long specific terms (e.g., "methyltransferase")

These terms often have exact matches in the corpus that ANN may miss.

Design:
- LexicalConfig: narrow, stable configuration bag
- LexicalResult: carries scores for future BM25-ish ranking
- LexicalBackend: protocol for swapping implementations (SQLite → FTS5 → etc)
- find_rare_terms: pure function for term extraction
"""
from __future__ import annotations

import logging
import re
import sqlite3
from dataclasses import dataclass, field
from functools import lru_cache
from typing import TYPE_CHECKING, Protocol

from litkit.retrieval.helpers import (
    _ACRONYM_MAX_LEN,
    _extract_query_terms,
    escape_like,
    normalize_for_search_py,
    sqlite_norm_expr,
)

if TYPE_CHECKING:
    from sqlite3 import Connection


@lru_cache(maxsize=256)
def _word_boundary_re(term: str) -> re.Pattern[str]:
    # ASCII alphanumeric boundaries (matching _TOKEN_RE), so 'rna' matches
    # 'RNA-seq', '(RNA)' and 'TNFα' but not 'journal' or 'internal'. An
    # optional plural "s", inhibitor "i", or number (plus one letter) suffix keeps
    # forms such as 'RNAs', 'RNAi', 'ACEi', 'TLR4', 'JAK2/STAT3' and 'STAT5a'.
    # IGNORECASE with ASCII mirrors SQLite's ASCII-only lower().
    return re.compile(
        rf"(?<![A-Za-z0-9]){re.escape(term)}(?:s|i|[0-9]+[A-Za-z]?)?(?![A-Za-z0-9])",
        re.IGNORECASE | re.ASCII,
    )


def _word_match(text: object, term: object) -> int:
    """SQLite function: 1 if ``term`` occurs in ``text`` on word boundaries, else 0.

    Takes the raw column so SQLite evaluates the sqlite_norm_expr() chain only
    once per row (for the LIKE prefilter). Of that chain, only soft-hyphen
    removal can change which characters are adjacent to a term, so it is the
    only replacement repeated here; Unicode dashes and subscript digits act as
    boundaries either way.
    """
    if not isinstance(text, str) or not isinstance(term, str) or not text or not term:
        return 0
    return 1 if _word_boundary_re(term).search(text.replace("\u00ad", "")) else 0


def _needs_word_boundary(norm_term: str) -> bool:
    return norm_term.isascii() and norm_term.isalpha() and len(norm_term) <= _ACRONYM_MAX_LEN


@dataclass
class LexicalConfig:
    """Configuration for lexical front-loading behavior.
    
    This is a dumb configuration bag - no behavior lives here.
    The caller (search_chunks_constrained) decides:
    - Whether global lexical is allowed (based on Stage-1 sparsity)
    - The actual cap given k
    
    Attributes:
        enabled: Master kill-switch for lexical search
        cap: Max lexical results (None => caller computes from k)
        limit: SQL LIMIT for lexical scan
        allow_global: Force global scope (ignore candidate filter)
        min_term_length: Threshold for long-term fallback
        max_terms: Cap # of rare terms to use
        require_rare_terms: Ignored; the long-term fallback runs whenever no digit or hyphen/underscore terms are found
    """
    enabled: bool = True
    cap: int | None = None
    limit: int = 200
    allow_global: bool = False
    min_term_length: int = 9
    max_terms: int = 8
    require_rare_terms: bool = True


@dataclass
class LexicalResult:
    """Result of lexical front-loading.
    
    Attributes:
        chunk_ids: Matching chunk IDs in score-descending order
        scores: chunk_id -> score (1.0 for now, BM25-ish later)
        terms_used: Which rare terms were searched
        scope: "candidates" or "global"
    """
    chunk_ids: list[int] = field(default_factory=list)
    scores: dict[int, float] = field(default_factory=dict)
    terms_used: list[str] = field(default_factory=list)
    scope: str = "candidates"


class LexicalBackend(Protocol):
    """Protocol for lexical search backends.
    
    Implement this to swap SQLite LIKE → FTS5 → Tantivy → etc.
    """
    
    def search(
        self,
        terms: list[str],
        candidate_papers: set[int] | None,
        config: LexicalConfig,
    ) -> LexicalResult:
        """Execute lexical search for rare terms.
        
        Args:
            terms: Rare terms to search for
            candidate_papers: Paper IDs to scope to (None = global)
            config: Lexical configuration
        
        Returns:
            LexicalResult with matching chunks, scores, and metadata
        """
        ...


def find_rare_terms(question: str, config: LexicalConfig) -> list[str]:
    """Extract rare/technical terms that benefit from exact match.

    This is a pure function - no DB dependencies, easy to test.

    Prioritizes:
    1. Terms with digits (H1N1, IL-6, CD4) or hyphens/underscores (P-gp, a_b)
    2. Long terms (config.min_term_length+) as fallback when tier 1 is empty
    3. 3-4 character all-uppercase acronyms (HIV, EGFR; TLRs -> tlr), ordered after higher
       tiers so they never crowd out digit/hyphen terms or disable fallback

    Args:
        question: The user's question
        config: LexicalConfig with min_term_length and max_terms

    Returns:
        List of rare terms, capped at config.max_terms
    """
    # Use shared extraction so acronym flags are preserved before lowercasing
    terms = _extract_query_terms(question)

    # Priority 1: digits or hyphens/underscores
    primary = [t for t, _ in terms if any(ch.isdigit() for ch in t) or any(ch in "-_" for ch in t)]
    primary_set = set(primary)

    # Priority 3: 3-4 char all-uppercase acronyms not already in priority 1
    acronyms = [t for t, is_acronym in terms if is_acronym and t not in primary_set]

    if primary:
        rare = primary + acronyms
    else:
        # Priority 2 fallback: long terms still run even when acronyms are present
        long_terms = [t for t, _ in terms if len(t) >= config.min_term_length]
        long_set = set(long_terms)
        rare = long_terms + [t for t in acronyms if t not in long_set]

    return rare[: config.max_terms]


class SqliteLexicalBackend:
    """SQLite LIKE-based lexical search backend.
    
    This is the default backend. Uses normalized LIKE patterns
    for unicode-aware substring matching.
    
    Future backends might use FTS5, Tantivy, or external indices.
    """
    
    def __init__(
        self,
        db_conn: "Connection",
        load_temp_candidates,
    ):
        """Initialize with DB connection and temp table loader.
        
        Args:
            db_conn: SQLite connection
            load_temp_candidates: Function to populate cand_papers table
        """
        self.db_conn = db_conn
        self.load_temp_candidates = load_temp_candidates
        self._warn_once = False
        self.db_conn.create_function("litkit_word_match", 2, _word_match, deterministic=True)
    
    def search(
        self,
        terms: list[str],
        candidate_papers: set[int] | None,
        config: LexicalConfig,
    ) -> LexicalResult:
        """Execute LIKE-based lexical search.
        
        SQL ORDER BY priorities:
        1. Abstract chunks (ord = -1) first
        2. Title matches
        3. PMID presence (indexed in PubMed)
        4. PMCID presence
        5. Chunk ID (stable ordering)
        """
        if not terms or not config.enabled:
            return LexicalResult(scope="global" if candidate_papers is None else "candidates")
        
        scope = "global" if candidate_papers is None else "candidates"
        
        # Build LIKE clause with normalization; short alphabetic terms (such as
        # 3-4 char acronyms) also require word boundaries so 'rna' does not
        # match 'journal' or 'internal'.
        norm = sqlite_norm_expr("c.text")
        like_parts: list[str] = []
        params: list[object] = []
        for t in terms:
            nt = normalize_for_search_py(t)
            like_param = f"%{escape_like(nt)}%"
            if _needs_word_boundary(nt):
                like_parts.append(
                    f"({norm} LIKE ? ESCAPE '\\' AND litkit_word_match(c.text, ?))"
                )
                params.extend([like_param, nt])
            else:
                like_parts.append(f"{norm} LIKE ? ESCAPE '\\'")
                params.append(like_param)
        like_clause = " OR ".join(like_parts)

        # Title hint for sorting (prefer chunks from papers with matching title)
        title_hint = normalize_for_search_py(terms[0] if terms else "")
        title_norm = sqlite_norm_expr("p.title")
        if title_hint and _needs_word_boundary(title_hint):
            title_expr = (
                f"({title_norm} LIKE ? ESCAPE '\\' AND litkit_word_match(p.title, ?))"
            )
            title_params: list[object] = [f"%{escape_like(title_hint)}%", title_hint]
        else:
            title_expr = f"{title_norm} LIKE ? ESCAPE '\\'"
            title_params = [f"%{escape_like(title_hint)}%" if title_hint else "%"]

        cur = self.db_conn.cursor()
        chunk_ids: list[int] = []

        try:
            if scope == "global":
                cur.execute(
                    f"""
                    SELECT c.id
                    FROM chunks c
                    JOIN papers p ON p.id = c.paper_id
                    WHERE ({like_clause})
                    ORDER BY (c.ord = -1) DESC,
                            ({title_expr}) DESC,
                            (p.pmid IS NOT NULL) DESC,
                            (p.pmcid IS NOT NULL) DESC,
                            c.id ASC
                    LIMIT ?
                    """,
                    params + title_params + [config.limit],
                )
            else:
                # Scope to candidate papers
                self.load_temp_candidates(self.db_conn, list(candidate_papers))
                cur.execute(
                    f"""
                    SELECT c.id
                    FROM chunks c
                    JOIN papers p ON p.id = c.paper_id
                    WHERE ({like_clause})
                    AND c.paper_id IN (SELECT id FROM cand_papers)
                    ORDER BY (c.ord = -1) DESC,
                            ({title_expr}) DESC,
                            (p.pmid IS NOT NULL) DESC,
                            (p.pmcid IS NOT NULL) DESC,
                            c.id ASC
                    LIMIT ?
                    """,
                    params + title_params + [config.limit],
                )
            chunk_ids = [row[0] for row in cur.fetchall()]
            
        except sqlite3.OperationalError as e:
            if not self._warn_once:
                self._warn_once = True
                logging.warning(
                    "[lexical] disabled: %s: %s (scope=%s)",
                    e.__class__.__name__, e, scope,
                )
            return LexicalResult(terms_used=terms, scope=scope)
        
        # Build scores dict (1.0 for all matches - placeholder for BM25)
        scores = {cid: 1.0 for cid in chunk_ids}
        
        return LexicalResult(
            chunk_ids=chunk_ids,
            scores=scores,
            terms_used=terms,
            scope=scope,
        )


def lexical_search(
    terms: list[str],
    *,
    config: LexicalConfig,
    backend: LexicalBackend,
    candidate_papers: set[int] | None = None,
) -> LexicalResult:
    """Main entry point for lexical search.
    
    Delegates to the backend implementation. This thin wrapper
    exists to provide a stable interface regardless of backend.
    
    Args:
        terms: Rare terms from find_rare_terms()
        config: LexicalConfig
        backend: LexicalBackend implementation
        candidate_papers: Paper IDs to scope to (None = global)
    
    Returns:
        LexicalResult from the backend
    """
    return backend.search(terms, candidate_papers, config)


def merge_lexical_and_ann(
    lexical: LexicalResult,
    ann_ranked: list[tuple[int, float]],
    k: int,
    lexical_cap: int,
) -> list[int]:
    """Interleave lexical and ANN results.
    
    Strategy: alternate lexical/ANN, dedupe, cap lexical contribution.
    Lexical results are already in score-descending order.
    
    Args:
        lexical: LexicalResult from lexical_search()
        ann_ranked: ANN results as (chunk_id, distance) tuples
        k: Final number of chunks to return
        lexical_cap: Max lexical items to include
    
    Returns:
        Merged list of chunk IDs, up to k items
    """
    lexical_ids = lexical.chunk_ids[:lexical_cap]
    
    seen: set[int] = set()
    merged: list[int] = []
    i = j = 0
    
    while len(merged) < k and (i < len(lexical_ids) or j < len(ann_ranked)):
        # Take from lexical
        if i < len(lexical_ids):
            cid = lexical_ids[i]
            i += 1
            if cid not in seen:
                seen.add(cid)
                merged.append(cid)
        
        if len(merged) >= k:
            break
        
        # Take from ANN
        if j < len(ann_ranked):
            cid, _ = ann_ranked[j]
            j += 1
            if cid not in seen:
                seen.add(cid)
                merged.append(cid)
    
    return merged[:k]
