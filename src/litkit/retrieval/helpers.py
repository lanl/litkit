# src/litkit/retrieval/helpers.py
"""Helper functions for retrieval operations.

Contains query term extraction, text normalization, and SQL helpers.
"""
from __future__ import annotations

import re
import unicodedata
from pathlib import Path

# Stopwords for query term filtering
_STOPWORDS = {
    "the", "and", "for", "with", "that", "this", "from", "into", "your",
    "about", "does", "what", "when", "where", "which", "who", "whom",
    "whose", "why", "how", "are", "is", "was", "were", "be", "been",
    "being", "of", "on", "in", "to", "a", "an", "as", "by", "at", "it",
    "its", "their", "them", "we", "you", "i", "can", "did", "not", "may",
    "has", "had", "but", "one", "use", "will",
}
# "all" is deliberately absent: as "ALL" it is acute lymphoblastic leukemia.

_ACRONYM_MAX_LEN = 4
_ALPHA_WORD_RE = re.compile(r"[A-Za-z]+")
# Lowercase plural "s" on an all-caps token ("TLRs", "RCTs", "CD4s").
_CAPS_PLURAL_S_RE = re.compile(r"(?<=[A-Z0-9])s\b")
# In all-caps text, a word this long with 2+ vowels reads as ordinary prose
# (LYMPHOMA, SIGNALING, CANCER), while long acronyms are usually vowel-poor
# (CRISPR, NSCLC, VEGFR). Five-letter words are ambiguous (COVID vs TUMOR), so
# they are not evidence either way.
_PROSE_WORD_MIN_LEN = 6
_VOWELS = frozenset("AEIOU")
_TOKEN_RE = re.compile(r"[A-Za-z0-9]+(?:[-_][A-Za-z0-9]+)*")
_EN_FIGURE_DASH_BETWEEN_ALNUM_RE = re.compile(r"(?<=[A-Za-z0-9])[\u2012\u2013](?=[A-Za-z0-9])")

# Single source of truth shared by sqlite_norm_expr() and normalize_for_search_py().
_SQLITE_NORM_REPLACEMENTS: tuple[tuple[str, str], ...] = (
    ("\u00ad", ""),   # soft hyphen (strip)
    ("\u2010", "-"),  # hyphen
    ("\u2011", "-"),  # non-breaking hyphen
    ("\u2012", "-"),  # figure dash
    ("\u2013", "-"),  # en dash
    ("\u2014", "-"),  # em dash
    ("\u2212", "-"),  # minus sign
    *zip("₀₁₂₃₄₅₆₇₈₉", "0123456789", strict=True),
)
_SQLITE_NORM_TRANS = str.maketrans(dict(_SQLITE_NORM_REPLACEMENTS))

# Tokenization mapping derived from _SQLITE_NORM_REPLACEMENTS (no NFKC until #20):
# em dashes separate words instead of joining them, and en/figure dashes are handled
# contextually so "Michaelis–Menten" joins while "cells – specifically" splits.
_TOKENIZE_TRANS = str.maketrans(
    {
        **{
            ch: repl
            for ch, repl in _SQLITE_NORM_REPLACEMENTS
            if ch not in ("\u2012", "\u2013", "\u2014")
        },
        "\u2014": " ",
    }
)


def _normalize_for_tokenize(s: str) -> str:
    """Normalize SQLite-compatible dashes/subscripts without fusing prose."""
    out = s.translate(_TOKENIZE_TRANS)
    out = _EN_FIGURE_DASH_BETWEEN_ALNUM_RE.sub("-", out)
    return out.replace("\u2012", " ").replace("\u2013", " ")


def _is_prose_word(word: str) -> bool:
    """Whether an all-caps word reads as ordinary prose rather than an acronym."""
    lowered = word.lower()
    if lowered in _STOPWORDS and lowered != "and":
        return True
    return len(word) >= _PROSE_WORD_MIN_LEN and sum(ch in _VOWELS for ch in word.upper()) >= 2


def _is_all_caps_prose(s: str) -> bool:
    """Detect all-caps sentences/headings where uppercase does not mark acronyms.

    True only when the text has no lowercase ASCII letters (ignoring the plural
    "s" of tokens like "TLRs") and contains a stopword or a long, vowel-rich word:
    "WHAT IS THE ROLE OF RNA" and "B CELL LYMPHOMA" are prose, while keyword
    queries such as "EGFR NSCLC" or "HIV CRISPR" keep their acronyms.
    """
    if any(ch.isascii() and ch.islower() for ch in _CAPS_PLURAL_S_RE.sub("", s)):
        return False
    return any(_is_prose_word(w) for w in _ALPHA_WORD_RE.findall(s) if len(w) >= 2)


def _acronym_stem(token: str) -> str | None:
    """Return the 3-4 character all-caps acronym in a token, or None.

    A lowercase plural "s" is dropped ("TLRs" -> "TLR") so the term also matches
    the singular and numbered forms in the corpus.
    """
    stem = token[:-1] if len(token) > 3 and token.endswith("s") else token
    if 3 <= len(stem) <= _ACRONYM_MAX_LEN and stem.isupper():
        return stem
    return None


def _extract_query_terms(s: str) -> list[tuple[str, bool]]:
    """Extract normalized query terms paired with an acronym flag.

    Applies SQLite-compatible dash and subscript normalization (without NFKC)
    before tokenizing ASCII alphanumeric/hyphen/underscore words of at least 3
    characters, checking uppercase status before lowercasing. All-uppercase
    3-4 character tokens, and their lowercase-"s" plurals, are flagged as
    acronyms unless the input is all-caps prose.
    """
    normalized = _normalize_for_tokenize(s)
    allow_acronyms = not _is_all_caps_prose(normalized)
    out: list[tuple[str, bool]] = []
    seen: set[str] = set()
    for w in _TOKEN_RE.findall(normalized):
        if len(w) < 3:
            continue
        stem = _acronym_stem(w) if allow_acronyms else None
        term = (stem or w).lower()
        if term in _STOPWORDS or term in seen:
            continue
        is_acronym = stem is not None
        if len(w) >= 5 or is_acronym or any(ch.isdigit() for ch in w) or "_" in w or "-" in w:
            seen.add(term)
            out.append((term, is_acronym))
    return out


def query_terms(s: str) -> list[str]:
    """Extract meaningful query terms from a string.

    Normalizes SQLite-compatible dashes and subscript digits, extracts
    hyphen/underscore-joined ASCII alphanumeric tokens of 3+ characters,
    filters out stopwords, and lowercases kept terms while preserving order.
    Keeps tokens that are:
    - 5+ characters long
    - 3-4 character all-uppercase acronyms, plural "s" dropped (unless input
      is all-caps prose)
    - Contain digits
    - Contain underscores or hyphens

    Args:
        s: Input string (typically a question)

    Returns:
        List of unique query terms in original order
    """
    return [term for term, _ in _extract_query_terms(s)]


def sqlite_norm_expr(field: str = "text") -> str:
    """Build a SQL expression that normalizes unicode variants.
    
    Normalizes:
    - Hyphen/minus variants to ASCII '-'
    - Subscript digits to ASCII digits
    - Lowercase
    
    Args:
        field: SQL column name to wrap
    
    Returns:
        SQL expression string
    """
    f = f"lower({field})"
    for ch, repl in _SQLITE_NORM_REPLACEMENTS:
        f = f"replace({f}, '{ch}', '{repl}')"
    return f


def escape_like(s: str, esc: str = "\\") -> str:
    """Escape special characters for SQL LIKE patterns.
    
    Args:
        s: Input string
        esc: Escape character (default backslash)
    
    Returns:
        Escaped string safe for LIKE
    """
    # Order matters: escape the escape char first
    s = s.replace(esc, esc + esc)
    s = s.replace("%", esc + "%")
    s = s.replace("_", esc + "_")
    return s


def normalize_for_search_py(s: str) -> str:
    """Python-side text normalization matching SQLite normalization.
    
    Applies the same transformations as sqlite_norm_expr() but in Python,
    ensuring query terms match what's in the database.
    
    Args:
        s: Input string
    
    Returns:
        Normalized string
    """
    return unicodedata.normalize("NFKC", s).lower().translate(_SQLITE_NORM_TRANS)


def avg_chunks_for_papers(
    pids: list[int],
    *,
    db_path: Path,
    connect_db,
    load_temp_candidates,
) -> float:
    """Calculate average chunks per paper for a list of paper IDs.
    
    Args:
        pids: List of paper IDs
        db_path: Path to SQLite database
        connect_db: Function to connect to DB
        load_temp_candidates: Function to load temp candidates table
    
    Returns:
        Average number of chunks per paper (0.0 if no papers)
    """
    if not pids:
        return 0.0
    conn = connect_db(db_path)
    try:
        load_temp_candidates(conn, pids)
        rows = conn.execute(
            """
            SELECT cp.id, COUNT(c.id)
            FROM cand_papers cp
            LEFT JOIN chunks c ON c.paper_id = cp.id
            GROUP BY cp.id
            """
        ).fetchall()
        return 0.0 if not rows else (sum(n for _, n in rows) / float(len(pids)))
    finally:
        conn.close()
