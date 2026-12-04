"""Unicode text normalization shared by SQLite and lexical queries."""

import re
import sqlite3
import unicodedata


_DOI_PREFIX_RE = re.compile(r"^(?:https?://(?:dx\.)?doi\.org/|doi:\s*)", re.IGNORECASE)


def normalize_doi(value: str) -> str:
    """Compare bare DOI identifiers with resolver URLs stored by older releases."""
    return _DOI_PREFIX_RE.sub("", (value or "").strip()).strip().lower()


def fold_search_dashes(text: str) -> str:
    """Fold dash variants after NFKC and remove discretionary hyphens."""
    for dash in "‐‒–—−":
        text = text.replace(dash, "-")
    return text.replace("\u00ad", "")


def normalize_for_search_py(s: str) -> str:
    """Normalize compatibility characters, case and dashes for lexical matching."""
    if s.isascii():
        return s.lower()
    return fold_search_dashes(unicodedata.normalize("NFKC", s).lower())


def _sqlite_normalize(text: str | None) -> str | None:
    return None if text is None else normalize_for_search_py(text)


_NON_ASCII = re.compile(r"[^\x00-\x7f]")


def fts_terms(text: str | None) -> str:
    """Tokenize with the ASCII word boundaries used by exact passage search.

    Isolate each non-ASCII code point so identifiers next to Greek letters or
    unspaced prose can still be found. The exact predicate verifies candidates.
    """
    normalized = normalize_for_search_py(text or "")
    if normalized.isascii():
        return normalized
    return _NON_ASCII.sub(lambda match: " " if match[0].isspace() else f" u{ord(match[0]):x} ", normalized)


def register_search_normalizer(conn: sqlite3.Connection) -> None:
    """Enable sqlite_norm_expr() on a caller-supplied SQLite connection."""
    conn.create_function("litkit_fts_terms", 1, fts_terms, deterministic=True)
    conn.create_function("litkit_normalize", 1, _sqlite_normalize, deterministic=True)


def sqlite_norm_expr(field: str = "text") -> str:
    """SQL for normalized text on a LitKit connection or one with register_search_normalizer()."""
    return f"litkit_normalize(CAST({field} AS TEXT))"
