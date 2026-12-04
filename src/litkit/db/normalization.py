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


def register_search_normalizer(conn: sqlite3.Connection) -> None:
    """Enable sqlite_norm_expr() on a caller-supplied SQLite connection."""
    conn.create_function("litkit_normalize", 1, _sqlite_normalize, deterministic=True)


def sqlite_norm_expr(field: str = "text") -> str:
    """SQL for normalized text on a LitKit connection or one with register_search_normalizer()."""
    return f"litkit_normalize(CAST({field} AS TEXT))"
