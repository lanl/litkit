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

from litkit.db.normalization import register_search_normalizer
from litkit.retrieval.helpers import (
    _ACRONYM_MAX_LEN,
    _MEASUREMENT_RE,
    _RAISED_ACRONYM_RE,
    _RAISED_DIGITS_RE,
    _cited_reading,
    _extract_query_terms,
    _has_digit_or_joiner,
    _query_spellings,
    _superscript_pattern,
    escape_like,
    normalize_for_search_py,
    sqlite_norm_expr,
)

if TYPE_CHECKING:
    from sqlite3 import Connection


_NUMBERED_ACRONYM_RE = re.compile(r"[0-9]+([a-z]{3,4})")


@lru_cache(maxsize=256)
def _word_boundary_re(term: str) -> re.Pattern[str]:
    # ASCII alphanumeric boundaries allow matches in 'RNA-seq', '(RNA)' and
    # 'TNFα' while excluding substrings in 'journal' or 'internal'. An
    # optional plural "s", inhibitor "i", or number (plus one letter) suffix keeps
    # forms such as 'RNAs', 'RNAi', 'ACEi', 'TLR4', 'JAK2/STAT3' and 'STAT5a'.
    suffix = r"(?:s|i|[0-9]+[A-Za-z]?)?" if term.isalpha() else "s?"
    return re.compile(rf"(?<![A-Za-z0-9]){re.escape(term)}{suffix}(?![A-Za-z0-9])")


def _word_match(text: object, term: object) -> int:
    """Match a normalized acronym, including a word ending at a pasted footnote."""
    if not isinstance(text, str) or not isinstance(term, str):
        return 0
    normalized = normalize_for_search_py(text)
    if term not in normalized:
        return 0
    boundary = _word_boundary_re(term)
    if boundary.search(normalized):
        return 1
    if term[0:1].isdecimal() and not text.isascii():
        # A raised mass starts a labelled group even inside another formula,
        # as in CH₃¹³COOH. A longer ASCII specimen ID has no such boundary.
        labelled = _RAISED_DIGITS_RE.sub(r" \g<0>", text)
        if labelled != text and boundary.search(normalize_for_search_py(labelled)):
            return 1
    if not text.isascii() and (raised := _superscript_pattern(text)):
        cited = normalize_for_search_py(_cited_reading(text, raised))
        return int(boundary.search(cited) is not None)
    return 0


def _needs_word_boundary(norm_term: str) -> bool:
    return norm_term.isascii() and norm_term.isalpha() and len(norm_term) <= _ACRONYM_MAX_LEN


def _number_match(text: object, term: object) -> int:
    """Match literal or compatibility digits without joining a base to its exponent."""
    if not isinstance(text, str) or not isinstance(term, str):
        return 0
    if term in text:
        return 1
    if text.isascii() or term not in normalize_for_search_py(text):
        return 0
    return int(term in normalize_for_search_py(_query_spellings(text)[0]))


def _match_spec(term: str) -> tuple[str | None, str]:
    if _needs_word_boundary(term):
        return "litkit_word_match", term
    if term.isdecimal():
        return "litkit_number_match", term
    return None, f"%{escape_like(term)}%"


def _match_sql(field: str, function: str | None, argument: str) -> str:
    if function is not None:
        return f"{function}({field}, {argument})"
    return f"{sqlite_norm_expr(field)} LIKE {argument} ESCAPE '\\'"


def _has_sql_function(conn: sqlite3.Connection, call: str) -> bool:
    """Check whether the connection can prepare a call with this name and arity."""
    try:
        conn.execute(f"EXPLAIN SELECT {call}").close()
    except sqlite3.OperationalError as exc:
        if str(exc).startswith(("no such function:", "wrong number of arguments to function ")):
            return False
        raise
    return True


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
    4. Numeric measurements (10µM, 25mg) when there are no more specific terms

    Args:
        question: The user's question
        config: LexicalConfig with min_term_length and max_terms

    Returns:
        List of rare terms, capped at config.max_terms. An ambiguous leading
        superscript stays attached so a backend can resolve it within the search scope.
    """
    primary = []
    long_terms = []
    acronyms = []
    measurements = []
    for index, spelling in enumerate(_query_spellings(question)):
        # A possible citation on “patients¹” must leave the long-term fallback
        # available in the citation reading of “methyltransferase in patients¹”.
        technical = []
        descriptive = []
        spelling_acronyms = []
        for term, acronym in _extract_query_terms(spelling):
            lowered = term.lower()
            if _MEASUREMENT_RE.fullmatch(term):
                measurements.append(lowered)
            elif _has_digit_or_joiner(term):
                technical.append(lowered)
            else:
                if len(lowered) >= config.min_term_length:
                    descriptive.append(lowered)
                if acronym:
                    spelling_acronyms.append(lowered)
        if index:
            # For a leading note on an acronym (¹HIV), search HIV before the
            # possible numbered alias. A literal 1HIV is present in both views.
            preferred = []
            for term in primary:
                plain = term.lstrip("0123456789")
                if plain != term and term not in technical:
                    if plain.endswith("s") and plain[:-1] in spelling_acronyms:
                        plain = plain[:-1]
                    if plain in spelling_acronyms:
                        preferred.append(plain)
                preferred.append(term)
            primary = preferred
        acronyms.extend(spelling_acronyms)
        if technical:
            primary.extend(technical)
        else:
            long_terms.extend(descriptive)

    # Apply priority and the term budget once, across all readings. A numbered
    # identifier such as marker² keeps its place ahead of short acronyms.
    ranked = primary + long_terms + acronyms or measurements
    return list(dict.fromkeys(ranked))[: config.max_terms]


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
        5. Matching a numbered acronym when its bare form was also requested
        6. Chunk ID (stable ordering)
        """
        if not terms or not config.enabled:
            return LexicalResult(scope="global" if candidate_papers is None else "candidates")
        
        scope = "global" if candidate_papers is None else "candidates"
        
        source = "FROM chunks c JOIN papers p ON p.id = c.paper_id"
        scope_clause = (
            "" if candidate_papers is None else "AND c.paper_id IN (SELECT id FROM cand_papers)"
        )
        params: dict[str, str | int] = {"limit": config.limit}
        choices = []
        specs = []
        specific_matches = []
        normalized_terms = [normalize_for_search_py(term) for term in terms]
        for i, (term, normalized) in enumerate(zip(terms, normalized_terms, strict=True)):
            parameter = f"term{i}"
            argument = f":{parameter}"
            if marked := _RAISED_ACRONYM_RE.fullmatch(term):
                # A mass on a short acronym may be a table note. Resolve that
                # term once in the same scope and snapshot as the ranked hits.
                name, value = "litkit_word_match", normalized
                exact = _match_sql("c.text", name, argument)
                choices.append(
                    f"CASE WHEN EXISTS (SELECT 1 {source} WHERE {exact} {scope_clause}) "
                    f"THEN {argument} ELSE :plain{i} END AS {parameter}"
                )
                params[f"plain{i}"] = marked[2].lower()
                argument = f"chosen.{parameter}"
            else:
                name, value = _match_spec(normalized)
                numbered = _NUMBERED_ACRONYM_RE.fullmatch(normalized)
                if numbered and numbered[1] in normalized_terms:
                    # Explicit plain-string alternatives request both. Break
                    # otherwise equal ranks in favor of the exact numbered hit.
                    params[f"label{i}"] = normalized
                    specific_matches.append(_match_sql("c.text", "litkit_word_match", f":label{i}"))
            params[parameter] = value
            specs.append((name, argument))
        with_clause = ""
        if choices:
            with_clause = f"WITH chosen AS (SELECT {', '.join(choices)})"
            source += " CROSS JOIN chosen"
        like_clause = " OR ".join(_match_sql("c.text", *spec) for spec in specs)
        title_expr = _match_sql("p.title", *specs[0])
        specific_order = f"({' OR '.join(specific_matches)}) DESC," if specific_matches else ""
        cur = self.db_conn.cursor()
        chunk_ids: list[int] = []

        try:
            # Probe only functions this query needs. Replacing an existing one
            # can fail while a client cursor is active, and a locked database
            # must follow the same lexical fallback as the SELECT below.
            required = {name for name, _ in specs}
            if None in required and not _has_sql_function(self.db_conn, "litkit_normalize(NULL)"):
                register_search_normalizer(self.db_conn)
            for name, matcher in (("litkit_word_match", _word_match), ("litkit_number_match", _number_match)):
                if name in required and not _has_sql_function(self.db_conn, f"{name}(NULL, NULL)"):
                    self.db_conn.create_function(name, 2, matcher, deterministic=True)
            if candidate_papers is not None:
                self.load_temp_candidates(self.db_conn, list(candidate_papers))

            cur.execute(
                f"""
                {with_clause} SELECT c.id {source}
                WHERE ({like_clause}) {scope_clause}
                ORDER BY (c.ord = -1) DESC,
                         ({title_expr}) DESC,
                         (p.pmid IS NOT NULL) DESC,
                         (p.pmcid IS NOT NULL) DESC,
                         {specific_order} c.id ASC
                LIMIT :limit
                """,
                params,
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
