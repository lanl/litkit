# src/litkit/retrieval/progressive.py
"""Progressive-disclosure retrieval APIs for AI coding agents and downstream tools.

Provides four composable read-only retrieval operations (ADR 0006):
- search_papers(): Stage-1 / metadata paper search with optional filters
- search_passages(): hybrid, semantic, or exact lexical/FTS5 passage search
- get_chunk_context(): expand neighboring chunks [ord - window .. ord + window]
- get_paper(): retrieve full paper metadata, abstract, and ordered sections/chunks

Design notes:
- Pure-SQLite paths (exact passage search, lexical paper search, chunk context,
  full paper inspection) avoid importing faiss, numpy, or torch.
- Every query handles read-only and legacy SQLite databases that lack optional
  columns (doi, year, authors, journal, source_path, doc_id, page, section).
"""

from __future__ import annotations

import json
import warnings
import math
import re
import sqlite3
from collections import Counter
from collections.abc import Collection, Iterator, Mapping, Sequence
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, Any

from litkit.db.handoff import readable_database
from litkit.db.normalization import normalize_for_search_py, register_search_normalizer
from litkit.db.schema import (
    get_stage1_mode,
    optional_chunk_columns,
    optional_paper_columns,
    table_columns,
)
from litkit.frontload.cap import cap_chunks_per_paper
from litkit.retrieval.evidence import (
    StaleHandleError,
    check_passage,
    evidence_handle,
    parse_evidence_handle,
    source_digest,
)
from litkit.retrieval.helpers import _STOPWORDS, escape_like

if TYPE_CHECKING:
    from litkit.embeddings.base import Embedder


VALID_PASSAGE_MODES: tuple[str, ...] = ("hybrid", "semantic", "exact")
VALID_PAPER_MODES: tuple[str, ...] = ("auto", "semantic", "lexical", "hybrid")
_VALID_FILTER_KEYS = frozenset(
    {"year_from", "year_to", "author", "doi", "pmcid", "pmid", "journal", "types", "exclude_types"}
)

_EXACT_STOPWORDS = _STOPWORDS | {"or", "so", "if", "do", "no", "up", "out", "any", "all"}
_EXACT_TOKEN_RE = re.compile(r"[^\W_]+(?:[-_][^\W_]+)*")
_QUOTED_PHRASE_RE = re.compile(r'"([^"]+)"')
_DOI_PREFIX_RE = re.compile(r"^(?:https?://(?:dx\.)?doi\.org/|doi:\s*)", re.IGNORECASE)
_HANDLE_FRAGMENT_RE = re.compile(r"#(?:chunk:-?\d+|(?:chunk_id|p):\d+)$")
_PMCID_PREFIX_RE = re.compile(r"^pmcid:\s*", re.IGNORECASE)
_PMID_PREFIX_RE = re.compile(r"^pmid:\s*", re.IGNORECASE)
_TABLE_SECTION_RE = re.compile(
    r"^(?:table(?:\s|[:.\-]|$)|.+\s*>\s*table(?:\s|[:.\-]|$))", re.IGNORECASE
)

_K_RRF = 60.0
# Semantic shortlist whose papers the lexical half of hybrid paper search reranks.
_HYBRID_PAPER_SHORTLIST = 500


# ---------------------------------------------------------------------------
# Citation Handles & Normalization Helpers
# ---------------------------------------------------------------------------


def _normalize_doi(value: str) -> str:
    cleaned = _DOI_PREFIX_RE.sub("", (value or "").strip()).strip()
    return cleaned.lower()


def _normalize_pmcid(value: str) -> str:
    cleaned = _PMCID_PREFIX_RE.sub("", (value or "").strip()).strip()
    return cleaned.upper()


def _normalize_pmid(value: str) -> str:
    return _PMID_PREFIX_RE.sub("", (value or "").strip()).strip()


def format_paper_handle(
    paper_id: int,
    *,
    pmcid: str | None = None,
    pmid: str | None = None,
    doi: str | None = None,
    source_path: str | None = None,
) -> str:
    """Build a stable, verifiable paper-level citation handle.

    Uses only keys that resolve to one paper: PMCID and PMID are unique in `papers`,
    but a DOI is not (a PMC article and its PubMed record can share one), so `doi`
    is accepted for API compatibility and ignored.
    """
    del doi
    pmcid_s = (pmcid or "").strip()
    if pmcid_s:
        return f"pmcid:{pmcid_s}"
    pmid_s = (pmid or "").strip()
    if pmid_s:
        return f"pmid:{pmid_s}"
    src_s = (source_path or "").strip()
    if src_s:
        return f"file:{src_s}"
    return f"paper:{paper_id}"


def format_citation_handle(
    paper_id: int,
    ord: int,
    *,
    pmcid: str | None = None,
    pmid: str | None = None,
    doi: str | None = None,
    source_path: str | None = None,
    page: int | None = None,
) -> str:
    """Build a verifiable chunk-level citation handle (e.g. `pmcid:PMC...#chunk:14` or `file:paper.pdf#p:6`).

    Like `format_paper_handle`, never uses the DOI, which may be shared by two papers.
    """
    del doi
    pmcid_s = (pmcid or "").strip()
    if pmcid_s:
        return f"pmcid:{pmcid_s}#chunk:{ord}"
    pmid_s = (pmid or "").strip()
    if pmid_s:
        return f"pmid:{pmid_s}#chunk:{ord}"
    src_s = (source_path or "").strip()
    if src_s:
        if page is not None:
            return f"file:{src_s}#p:{page}"
        return f"file:{src_s}#chunk:{ord}"
    return f"paper:{paper_id}#chunk:{ord}"


def _is_table_chunk(section: str | None, text: str) -> bool:
    if section:
        return _TABLE_SECTION_RE.match(section.strip()) is not None
    stripped = (text or "").lstrip()
    return "\n| ---" in stripped or stripped.startswith("| ") and "\n|" in stripped


def _truncate_text(text: str, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    if max_chars <= 3:
        return text[:max_chars]
    sp = text.rfind(" ", 0, max_chars - 2)
    if sp > max_chars // 2:
        return text[:sp].rstrip() + "..."
    return text[: max_chars - 3].rstrip() + "..."


# ---------------------------------------------------------------------------
# SQLite Connection & Function Registration Helpers
# ---------------------------------------------------------------------------


def _has_sql_function(conn: sqlite3.Connection, call: str) -> bool:
    try:
        conn.execute(f"EXPLAIN SELECT {call}").close()
    except sqlite3.OperationalError as exc:
        if str(exc).startswith(("no such function:", "wrong number of arguments to function ")):
            return False
        raise
    return True


def _ensure_search_functions(conn: sqlite3.Connection) -> None:
    if not _has_sql_function(conn, "litkit_normalize(NULL)"):
        register_search_normalizer(conn)
    if not _has_sql_function(conn, "litkit_exact_match(NULL, NULL)"):
        conn.create_function("litkit_exact_match", 2, _sql_exact_match, deterministic=True)


@contextmanager
def _open_conn(
    conn: sqlite3.Connection | None,
    db_path: Path | None,
    connect_db=None,
) -> Iterator[sqlite3.Connection]:
    if conn is not None:
        _ensure_search_functions(conn)
        yield conn
        return
    if db_path is None:
        raise ValueError("Either `conn` or `db_path` must be provided.")
    db_path = Path(db_path)
    if connect_db is not None:
        c = connect_db(db_path)
        try:
            _ensure_search_functions(c)
            yield c
        finally:
            c.close()
        return
    with readable_database(db_path) as reader:
        _ensure_search_functions(reader)
        yield reader


# ---------------------------------------------------------------------------
# Exact Token / Phrase Matching & Optional FTS5 Support
# ---------------------------------------------------------------------------


@lru_cache(maxsize=512)
def _exact_term_re(norm_term: str) -> re.Pattern[str]:
    if " " in norm_term:
        parts = [re.escape(part) for part in norm_term.split()]
        body = r"\s+".join(parts)
    else:
        body = re.escape(norm_term)
    return re.compile(rf"(?<![A-Za-z0-9_]){body}(?![A-Za-z0-9_])")


def _sql_exact_match(text: object, norm_term: object) -> int:
    if not isinstance(text, str) or not isinstance(norm_term, str) or not norm_term:
        return 0
    normalized = normalize_for_search_py(text)
    if " " not in norm_term and norm_term not in normalized:
        return 0
    return 1 if _exact_term_re(norm_term).search(normalized) is not None else 0


def extract_exact_terms(query: str) -> list[str]:
    """Extract normalized exact tokens and quoted phrases for biochemical/physics search.

    Preserves short domain tokens such as `Kd`, `pTyr`, `G12C`, `SOS1`, `SHP-2`,
    and `k_off` while filtering ordinary English stopwords when more specific
    tokens are present.
    """
    if not query or not query.strip():
        return []

    phrases: list[str] = []

    def _collect_phrase(match: re.Match[str]) -> str:
        norm = " ".join(normalize_for_search_py(match.group(1)).split())
        if norm:
            phrases.append(norm)
        return " "

    remainder = _QUOTED_PHRASE_RE.sub(_collect_phrase, query)
    norm_remainder = normalize_for_search_py(remainder)
    raw_tokens = _EXACT_TOKEN_RE.findall(norm_remainder)

    kept: list[str] = []
    fallback: list[str] = []
    for tok in raw_tokens:
        if len(tok) >= 2 and tok not in _EXACT_STOPWORDS:
            kept.append(tok)
        elif tok:
            fallback.append(tok)

    combined = phrases + (kept if (phrases or kept) else fallback)
    return list(dict.fromkeys(combined))


def _score_exact_text(text: str, terms: Sequence[str], *, title: str = "") -> tuple[int, float]:
    """Compute (matched_term_count, score) for exact token/phrase matches."""
    if not terms or not text:
        return 0, 0.0
    norm_text = normalize_for_search_py(text)
    norm_title = normalize_for_search_py(title) if title else ""
    matched = 0
    tf_sum = 0.0
    title_hits = 0
    for term in terms:
        if " " not in term and term not in norm_text:
            continue
        hits = len(_exact_term_re(term).findall(norm_text))
        if hits > 0:
            matched += 1
            tf_sum += 1.0 + math.log(hits)
            if norm_title and _exact_term_re(term).search(norm_title):
                title_hits += 1
    if matched == 0:
        return 0, 0.0
    coverage = matched / len(terms)
    score = (coverage * 10.0) + tf_sum + (0.5 * title_hits)
    return matched, round(score, 6)


def build_chunks_fts(conn: sqlite3.Connection) -> int:
    """Create or rebuild the optional external-content FTS5 index `chunks_fts`.

    Uses `tokenize="unicode61 tokenchars '-_'"` so hyphenated and underscored
    biochemical/physics identifiers (`SHP-2`, `k_off`, `IL-6`) stay intact.
    Returns the number of indexed chunk rows.
    """
    cols = table_columns(conn, "chunks")
    has_section = "section" in cols
    if has_section:
        conn.execute(
            "CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5("
            "text, section, content='chunks', content_rowid='id', "
            "tokenize=\"unicode61 tokenchars '-_'\")"
        )
    else:
        conn.execute(
            "CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5("
            "text, content='chunks', content_rowid='id', "
            "tokenize=\"unicode61 tokenchars '-_'\")"
        )
    conn.execute("INSERT INTO chunks_fts(chunks_fts) VALUES('rebuild')")
    count = int(conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0])
    return count


def _has_synced_chunks_fts(conn: sqlite3.Connection) -> bool:
    """Return True if an FTS5 `chunks_fts` table exists and matches `chunks` row count."""
    exists = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='chunks_fts'"
    ).fetchone()
    if not exists:
        return False
    try:
        fts_count = conn.execute("SELECT COUNT(*) FROM chunks_fts_docsize").fetchone()[0]
        chunk_count = conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
        return int(fts_count) == int(chunk_count) and int(chunk_count) > 0
    except sqlite3.OperationalError:
        return False


def _fts5_query_expr(terms: Sequence[str]) -> str:
    clauses: list[str] = []
    for term in terms:
        if not term:
            continue
        clauses.append('"' + term.replace('"', '""') + '"')
        if "-" in term:
            # FTS5 `unicode61 tokenchars '-_'` splits Unicode dash variants
            # (e.g. SHP–2) into adjacent tokens, which a space-separated phrase
            # matches before exact dash-folded regex verification.
            spaced = " ".join(part for part in term.split("-") if part)
            if spaced and spaced != term:
                clauses.append('"' + spaced.replace('"', '""') + '"')
    return " OR ".join(dict.fromkeys(clauses))


# ---------------------------------------------------------------------------
# Filter & Section SQL Builders
# ---------------------------------------------------------------------------


def _merge_filters(
    filters: Mapping[str, Any] | None,
    *,
    year_from: int | None = None,
    year_to: int | None = None,
    author: str | None = None,
    doi: str | None = None,
    pmcid: str | None = None,
    pmid: str | None = None,
    journal: str | None = None,
    types: Sequence[str] | str | None = None,
    exclude_types: Sequence[str] | str | None = None,
) -> dict[str, Any]:
    merged: dict[str, Any] = {}
    if filters:
        unknown = set(filters.keys()) - _VALID_FILTER_KEYS
        if unknown:
            raise ValueError(
                f"Unknown filter key(s): {sorted(unknown)}; expected subset of {sorted(_VALID_FILTER_KEYS)}"
            )
        for k, v in filters.items():
            if v is not None and v != "":
                merged[k] = v
    explicit = {
        "year_from": year_from,
        "year_to": year_to,
        "author": author,
        "doi": doi,
        "pmcid": pmcid,
        "pmid": pmid,
        "journal": journal, "types": types, "exclude_types": exclude_types,
    }
    for k, v in explicit.items():
        if v is not None and v != "":
            merged[k] = v
    return merged


class PublicationTypeWarning(UserWarning):
    """The requested type filter is unavailable on a legacy database."""


def _build_paper_filter_sql(
    conn: sqlite3.Connection,
    filters: Mapping[str, Any],
    *,
    alias: str = "p",
    result_warnings: list[str] | None = None,
) -> tuple[list[str], dict[str, Any]]:
    """Build parameterized SQL WHERE clauses for paper metadata filters."""
    if not filters:
        return [], {}
    cols = table_columns(conn, "papers")
    clauses: list[str] = []
    params: dict[str, Any] = {}

    for key in ("types", "exclude_types"):
        values = filters.get(key)
        if not values:
            continue
        from litkit.ingest.publication_types import PUBLICATION_TYPES

        names = [values] if isinstance(values, str) else list(values)
        if any(name not in PUBLICATION_TYPES for name in names):
            raise ValueError(f"Unknown publication type in {names!r}. Choose from {sorted(PUBLICATION_TYPES)}.")
        if "publication_types" not in cols:
            message = "This workspace lacks publication types. Rebuild to filter by type."
            if result_warnings is None:
                warnings.warn(message, PublicationTypeWarning, stacklevel=3)
            else:
                result_warnings.append(message)
            return ["1 = 0"], {}
        keys = [f"f_{key}_{i}" for i in range(len(names))]
        params.update(zip(keys, names, strict=True))
        placeholders = ",".join(":" + k for k in keys)
        exists = "EXISTS" if key == "types" else "NOT EXISTS"
        clauses.append(f"{alias}.publication_types IS NOT NULL AND {exists}"
                       f" (SELECT 1 FROM json_each({alias}.publication_types) WHERE value IN ({placeholders}))")

    if "year_from" in filters:
        if "year" not in cols:
            return ["1 = 0"], {}
        clauses.append(f"{alias}.year >= :f_year_from")
        params["f_year_from"] = int(filters["year_from"])

    if "year_to" in filters:
        if "year" not in cols:
            return ["1 = 0"], {}
        clauses.append(f"{alias}.year <= :f_year_to")
        params["f_year_to"] = int(filters["year_to"])

    if "doi" in filters:
        if "doi" not in cols:
            return ["1 = 0"], {}
        norm_doi = _normalize_doi(str(filters["doi"]))
        if not norm_doi:
            return ["1 = 0"], {}
        clauses.append(_ID_MATCH_SQL["doi"].format(a=alias).replace("?", ":f_doi"))
        params["f_doi"] = norm_doi

    if "pmcid" in filters:
        norm_pmc = _normalize_pmcid(str(filters["pmcid"]))
        if not norm_pmc:
            return ["1 = 0"], {}
        clauses.append(_ID_MATCH_SQL["pmcid"].format(a=alias).replace("?", ":f_pmcid"))
        params["f_pmcid"] = norm_pmc

    if "pmid" in filters:
        norm_pmid = _normalize_pmid(str(filters["pmid"]))
        if not norm_pmid:
            return ["1 = 0"], {}
        clauses.append(_ID_MATCH_SQL["pmid"].format(a=alias).replace("?", ":f_pmid"))
        params["f_pmid"] = norm_pmid

    if "author" in filters:
        if "authors" not in cols:
            return ["1 = 0"], {}
        raw_author = normalize_for_search_py(str(filters["author"]))
        author_tokens = [tok for tok in re.split(r"[\s,;]+", raw_author) if tok]
        if not author_tokens:
            return ["1 = 0"], {}
        for idx, tok in enumerate(author_tokens):
            key = f"f_author_{idx}"
            clauses.append(
                f"litkit_normalize(COALESCE({alias}.authors, '')) LIKE :{key} ESCAPE '\\'"
            )
            params[key] = f"%{escape_like(tok)}%"

    if "journal" in filters:
        if "journal" not in cols:
            return ["1 = 0"], {}
        norm_journal = normalize_for_search_py(str(filters["journal"])).strip()
        if not norm_journal:
            return ["1 = 0"], {}
        clauses.append(
            f"litkit_normalize(COALESCE({alias}.journal, '')) LIKE :f_journal ESCAPE '\\'"
        )
        params["f_journal"] = f"%{escape_like(norm_journal)}%"

    return clauses, params


def _normalize_sections_arg(sections: Sequence[str] | str | None) -> list[str]:
    if sections is None:
        return []
    if isinstance(sections, str):
        items = [sections]
    else:
        items = list(sections)
    out: list[str] = []
    for item in items:
        norm = " ".join(normalize_for_search_py(str(item)).split())
        if norm:
            out.append(norm)
    return list(dict.fromkeys(out))


def _section_matches(chunk_section: str | None, requested_sections: Sequence[str]) -> bool:
    if not requested_sections:
        return True
    if not chunk_section:
        return False
    norm = " ".join(normalize_for_search_py(chunk_section).split())
    if not norm:
        return False
    return any(req == norm or req in norm for req in requested_sections)


def _build_section_filter_sql(
    conn: sqlite3.Connection,
    requested_sections: Sequence[str],
    *,
    alias: str = "c",
) -> tuple[list[str], dict[str, Any]]:
    if not requested_sections:
        return [], {}
    if "section" not in table_columns(conn, "chunks"):
        return ["1 = 0"], {}
    parts: list[str] = []
    params: dict[str, Any] = {}
    for idx, req in enumerate(requested_sections):
        key = f"f_sec_{idx}"
        parts.append(f"litkit_normalize(COALESCE({alias}.section, '')) LIKE :{key} ESCAPE '\\'")
        params[key] = f"%{escape_like(req)}%"
    return ["(" + " OR ".join(parts) + ")"], params


# ---------------------------------------------------------------------------
# Paper Resolution & Payload Helpers
# ---------------------------------------------------------------------------


def _paper_select_sql(conn: sqlite3.Connection, alias: str = "p") -> str:
    p_cols = optional_paper_columns(conn, alias=alias)
    return (
        f"{alias}.id, {p_cols['doc_id']}, {alias}.pmid, {alias}.pmcid, "
        f"{p_cols['doi']}, {alias}.title, {alias}.abstract, "
        f"{p_cols['year']}, {p_cols['authors']}, {p_cols['journal']}, {p_cols['source_path']}, "
        f"{p_cols['article_type']}, {p_cols['publication_types']}, {p_cols['retracted']}"
    )


def _disambiguate_file_handles(conn: sqlite3.Connection, rows: list[dict[str, Any]]) -> None:
    """Keep filenames as metadata when a file handle cannot identify one record."""
    files = [row for row in rows if row["citation_handle"].startswith("file:")]
    if not files:
        return
    # Older suite releases truncate filenames at a literal '#'.
    paths = sorted({row["source_path"] for row in files if "#" not in row["source_path"]})
    owners: dict[str, int] = {}
    if "source_path" in table_columns(conn, "papers"):
        for i in range(0, len(paths), 500):
            batch = paths[i : i + 500]
            marks = ",".join("?" for _ in batch)
            owners.update(
                conn.execute(
                    f"SELECT source_path, MIN(id) FROM papers WHERE source_path IN ({marks}) "
                    "GROUP BY source_path HAVING count(*) = 1",
                    batch,
                )
            )
    for row in files:
        if owners.get(row["source_path"]) != row["paper_id"]:
            handle = f"paper:{row['paper_id']}"
            if row.get("ord") is not None:
                handle += f"#chunk:{row['ord']}"
            row["citation_handle"] = handle


def _type_fields(raw, types, retracted):
    return {"article_type": raw, "types": json.loads(types) if types else [],
            "retracted": bool(retracted) if retracted is not None else None}


def _row_to_paper_dict(
    row: tuple[Any, ...],
    *,
    chunk_count: int = 0,
    score: float | None = None,
) -> dict[str, Any]:
    paper_id = int(row[0])
    doc_id = row[1]
    pmid = row[2] or ""
    pmcid = row[3] or ""
    doi = row[4]
    title = row[5] or ""
    abstract = row[6] or ""
    year = int(row[7]) if row[7] is not None else None
    authors = row[8]
    journal = row[9]
    source_path = row[10]
    return {
        "paper_id": paper_id,
        "doc_id": doc_id,
        **_type_fields(*row[11:14]),
        "pmcid": pmcid,
        "pmid": pmid,
        "doi": doi,
        "title": title,
        "abstract": abstract,
        "year": year,
        "authors": authors,
        "journal": journal,
        "source_path": source_path,
        "chunk_count": int(chunk_count),
        "score": score,
        "citation_handle": format_paper_handle(
            paper_id, pmcid=pmcid, pmid=pmid, doi=doi, source_path=source_path
        ),
    }


# Identifier comparisons written so SQLite can use the partial indexes on `papers`
# (`papers_pmcid_uq`, `papers_pmid_uq`, `papers_doc_id_uq`, `papers_doi_lower`): a
# wrapped column such as `UPPER(TRIM(pmcid))` would scan every paper. Ingest stores
# these IDs stripped; PMCIDs are upper-case and DOIs compare case-insensitively.
_ID_MATCH_SQL = {
    "pmcid": "{a}.pmcid = ? AND {a}.pmcid <> ''",
    "pmid": "{a}.pmid = ? AND {a}.pmid <> ''",
    "doi": "lower({a}.doi) = ? AND {a}.doi <> ''",
    "doc_id": "{a}.doc_id = ? AND {a}.doc_id <> ''",
    "source_path": "{a}.source_path = ?",
    "source_suffix": "{a}.source_path LIKE ? ESCAPE '\\'",
}


class AmbiguousIdentifierError(ValueError):
    """The identifier matches multiple records. Candidates are the first two paper IDs."""

    def __init__(self, identifier: str, candidates: list[str]) -> None:
        self.identifier = identifier
        self.candidates = candidates
        super().__init__(
            f"{identifier!r} matches multiple papers, including {', '.join(candidates)}."
        )


def _lookup_id(
    conn: sqlite3.Connection, select: str, column: str, value: str
) -> tuple[Any, ...] | None:
    if not value:
        return None
    where = _ID_MATCH_SQL[column].format(a="p")
    parameter = f"%/{escape_like(value)}" if column == "source_suffix" else value
    rows = conn.execute(
        f"SELECT {select} FROM papers p WHERE {where} ORDER BY p.id LIMIT 2", (parameter,)
    ).fetchall()
    if len(rows) > 1:
        raise AmbiguousIdentifierError(value, [f"paper:{row[0]}" for row in rows])
    return rows[0] if rows else None


def _resolve_paper_row(conn: sqlite3.Connection, identifier: int | str) -> tuple[Any, ...] | None:
    """Resolve a paper row by paper_id, pmcid, pmid, doi, source_path, or doc_id."""
    select = _paper_select_sql(conn, "p")
    cols = table_columns(conn, "papers")

    if isinstance(identifier, int) and not isinstance(identifier, bool):
        return conn.execute(
            f"SELECT {select} FROM papers p WHERE p.id = ?", (identifier,)
        ).fetchone()

    raw = str(identifier or "").strip()
    if not raw:
        return None

    # Strip optional fragment suffix from citation handles (e.g. pmcid:PMC123#chunk:4)
    base = _HANDLE_FRAGMENT_RE.sub("", raw).strip()
    lower = base.lower()

    if lower.startswith("paper:"):
        pid_str = base[6:].strip()
        if pid_str.isdigit():
            return conn.execute(
                f"SELECT {select} FROM papers p WHERE p.id = ?", (int(pid_str),)
            ).fetchone()
        return None
    if lower.startswith("pmcid:"):
        return _lookup_id(conn, select, "pmcid", _normalize_pmcid(base[6:]))
    if lower.startswith("pmid:"):
        return _lookup_id(conn, select, "pmid", _normalize_pmid(base[5:]))
    if lower.startswith(
        ("doi:", "https://doi.org/", "http://doi.org/", "https://dx.doi.org/", "http://dx.doi.org/")
    ):
        if "doi" not in cols:
            return None
        return _lookup_id(conn, select, "doi", _normalize_doi(base))
    if lower.startswith("file:"):
        if "source_path" not in cols:
            return None
        src = base[5:].strip()
        row = _lookup_id(conn, select, "source_path", src)
        if row is not None:
            return row
        return _lookup_id(conn, select, "source_suffix", src)

    # Unprefixed lookup
    if lower.startswith("pmc"):
        row = _lookup_id(conn, select, "pmcid", base.upper())
        if row is not None:
            return row

    if base.startswith("10.") and "/" in base and "doi" in cols:
        row = _lookup_id(conn, select, "doi", base.lower())
        if row is not None:
            return row

    if base.isdigit():
        row = conn.execute(f"SELECT {select} FROM papers p WHERE p.id = ?", (int(base),)).fetchone()
        if row is not None:
            return row
        row = _lookup_id(conn, select, "pmid", base)
        if row is not None:
            return row

    # General fallback checks across identifiers
    for col, value in (
        ("pmcid", base.upper()),
        ("pmid", base),
        ("doi", _normalize_doi(base)),
        ("source_path", base),
        ("doc_id", base),
    ):
        if col not in cols:
            continue
        row = _lookup_id(conn, select, col, value)
        if row is not None:
            return row

    if "source_path" in cols:
        return _lookup_id(conn, select, "source_suffix", base)

    return None


@contextmanager
def _checked_paper_row(
    db: sqlite3.Connection,
    identifier: int | str,
    requested_ord: int | None = None,
) -> Iterator[tuple[Any, ...] | None]:
    parsed = parse_evidence_handle(str(identifier))
    if parsed is None:
        yield _resolve_paper_row(db, identifier)
        return
    base, ordinal, _ = parsed
    if requested_ord is not None and requested_ord != ordinal:
        raise ValueError(f"The evidence handle names ordinal {ordinal}.")
    # Share the caller's transaction or hold a stable snapshot through both
    # verification and expansion. Leave borrowed connections as we found them.
    started = not db.in_transaction
    if started:
        db.execute("BEGIN")
    try:
        try:
            row = _resolve_paper_row(db, base)
        except AmbiguousIdentifierError as exc:
            raise StaleHandleError(str(identifier)) from exc
        if row is None:
            raise StaleHandleError(str(identifier))
        check_passage(db, int(row[0]), str(identifier), parsed)
        yield row
    finally:
        if started:
            db.rollback()


def _chunk_counts_for_papers(conn: sqlite3.Connection, paper_ids: Sequence[int]) -> dict[int, int]:
    if not paper_ids:
        return {}
    counts: dict[int, int] = {}
    for i in range(0, len(paper_ids), 500):
        batch = list(paper_ids[i : i + 500])
        marks = ",".join("?" for _ in batch)
        for pid, cnt in conn.execute(
            f"SELECT paper_id, COUNT(*) FROM chunks WHERE paper_id IN ({marks}) GROUP BY paper_id",
            batch,
        ).fetchall():
            counts[int(pid)] = int(cnt)
    return counts


def _apply_max_chars_to_passages(
    passages: list[dict[str, Any]], max_chars: int | None
) -> list[dict[str, Any]]:
    if max_chars is None:
        return passages
    if max_chars <= 0:
        raise ValueError("`max_chars` must be a positive integer.")
    if not passages:
        return []
    out: list[dict[str, Any]] = []
    used = 0
    for idx, item in enumerate(passages):
        text = item.get("text") or ""
        if idx == 0 and len(text) > max_chars:
            clipped = dict(item)
            clipped["text"] = _truncate_text(text, max_chars)
            clipped["truncated"] = True
            out.append(clipped)
            break
        if used + len(text) > max_chars:
            break
        out.append(item)
        used += len(text)
    return out


def _apply_max_chars_to_papers(
    papers: list[dict[str, Any]], max_chars: int | None
) -> list[dict[str, Any]]:
    if max_chars is None:
        return papers
    if max_chars <= 0:
        raise ValueError("`max_chars` must be a positive integer.")
    if not papers:
        return []
    out: list[dict[str, Any]] = []
    used = 0
    for idx, item in enumerate(papers):
        title = item.get("title") or ""
        abstract = item.get("abstract") or ""
        item_len = len(title) + len(abstract)
        if idx == 0 and item_len > max_chars:
            clipped = dict(item)
            rem = max(0, max_chars - len(title))
            if rem > 0:
                clipped["abstract"] = _truncate_text(abstract, rem)
            else:
                clipped["title"] = _truncate_text(title, max_chars)
                clipped["abstract"] = ""
            clipped["truncated"] = True
            out.append(clipped)
            break
        if used + item_len > max_chars:
            break
        out.append(item)
        used += item_len
    return out


# ---------------------------------------------------------------------------
# 1. search_papers
# ---------------------------------------------------------------------------


def _fetch_papers_by_ids(
    conn: sqlite3.Connection,
    paper_ids: Sequence[int],
    scores: Mapping[int, float] | None = None,
) -> list[dict[str, Any]]:
    if not paper_ids:
        return []
    select = _paper_select_sql(conn, "p")
    rowmap: dict[int, tuple[Any, ...]] = {}
    for i in range(0, len(paper_ids), 500):
        batch = list(paper_ids[i : i + 500])
        marks = ",".join("?" for _ in batch)
        for row in conn.execute(
            f"SELECT {select} FROM papers p WHERE p.id IN ({marks})", batch
        ).fetchall():
            rowmap[int(row[0])] = row
    counts = _chunk_counts_for_papers(conn, paper_ids)
    out: list[dict[str, Any]] = []
    for pid in paper_ids:
        row = rowmap.get(int(pid))
        if row is None:
            continue
        score = float(scores[pid]) if scores is not None and pid in scores else None
        out.append(_row_to_paper_dict(row, chunk_count=counts.get(int(pid), 0), score=score))
    _disambiguate_file_handles(conn, out)
    return out


def _lexical_paper_search(
    conn: sqlite3.Connection,
    query: str,
    filter_clauses: list[str],
    filter_params: dict[str, Any],
    limit: int,
    paper_ids: Collection[int] | None = None,
) -> list[tuple[int, float]]:
    """Rank papers by exact token matches; `paper_ids` limits the scan to those papers."""
    terms = extract_exact_terms(query)
    if not terms:
        return []
    if paper_ids is not None:
        if not paper_ids:
            return []
        # Integers from our own semantic search, so they can be inlined safely.
        filter_clauses = [
            "p.id IN (" + ",".join(str(int(pid)) for pid in sorted(paper_ids)) + ")",
            *filter_clauses,
        ]
    p_cols = optional_paper_columns(conn, alias="p")
    params = dict(filter_params)
    match_exprs: list[str] = []
    title_exprs: list[str] = []
    for idx, term in enumerate(terms):
        key = f"t_{idx}"
        params[key] = term
        haystack = (
            f"COALESCE(p.title, '') || ' ' || COALESCE(p.abstract, '') || ' ' || "
            f"COALESCE({p_cols['authors']}, '') || ' ' || COALESCE({p_cols['journal']}, '') || ' ' || "
            f"COALESCE({p_cols['doi']}, '') || ' ' || COALESCE(p.pmcid, '') || ' ' || COALESCE(p.pmid, '')"
        )
        match_exprs.append(f"litkit_exact_match({haystack}, :{key})")
        title_exprs.append(f"litkit_exact_match(COALESCE(p.title, ''), :{key})")

    where_parts = list(filter_clauses)
    where_parts.append("(" + " OR ".join(match_exprs) + ")")
    where_sql = "WHERE " + " AND ".join(where_parts)
    score_sum_sql = " + ".join(match_exprs)
    title_sum_sql = " + ".join(title_exprs)
    scan_limit = max(limit * 10, 200)
    params["scan_limit"] = scan_limit

    rows = conn.execute(
        f"""
        SELECT p.id, p.title, p.abstract,
               {p_cols['authors']}, {p_cols['journal']}, {p_cols['doi']}, p.pmcid, p.pmid
        FROM papers p
        {where_sql}
        ORDER BY ({score_sum_sql}) DESC, ({title_sum_sql}) DESC, p.id ASC
        LIMIT :scan_limit
        """,
        params,
    ).fetchall()

    scored: list[tuple[int, float, int]] = []
    for row in rows:
        pid = int(row[0])
        title = row[1] or ""
        combined = " ".join(str(x) for x in row[1:] if x)
        matched, score = _score_exact_text(combined, terms, title=title)
        if matched > 0:
            scored.append((matched, score, pid))

    scored.sort(key=lambda item: (-item[0], -item[1], item[2]))
    return [(pid, score) for _, score, pid in scored[:limit]]


def _semantic_paper_search(
    conn: sqlite3.Connection,
    query: str,
    paper_index_path: Path,
    embedder: Embedder,
    filter_clauses: list[str],
    filter_params: dict[str, Any],
    limit: int,
    *,
    efsearch: int = 128,
) -> list[tuple[int, float]]:
    import faiss

    from litkit.index import faiss_load_cached
    from litkit.retrieval.search import faiss_search

    q = embedder.encode([query]).astype("float32", copy=False)
    faiss.normalize_L2(q)

    allowed_ids: set[int] | None = None
    if filter_clauses:
        where_sql = "WHERE " + " AND ".join(filter_clauses)
        allowed_ids = {
            int(row[0])
            for row in conn.execute(
                f"SELECT p.id FROM papers p {where_sql}", filter_params
            ).fetchall()
        }
        if not allowed_ids:
            return []

    ntotal = int(getattr(faiss_load_cached(paper_index_path), "ntotal", 0) or 0)
    if ntotal <= 0:
        return []

    k_fetch = (
        min(ntotal, max(limit * 5, 100)) if allowed_ids is not None else min(ntotal, max(limit, 1))
    )
    out: list[tuple[int, float]] = []
    seen: set[int] = set()
    max_k = min(ntotal, 10000)

    for attempt in range(3):
        ids, dists, _ = faiss_search(paper_index_path, q, k_fetch, efSearch=efsearch)
        for pid, dist in zip(ids, dists, strict=True):
            pid_i = int(pid)
            if pid_i in seen:
                continue
            seen.add(pid_i)
            if allowed_ids is not None and pid_i not in allowed_ids:
                continue
            out.append((pid_i, float(dist)))
            if len(out) >= limit:
                return out
        if allowed_ids is None or k_fetch >= max_k or len(ids) < k_fetch or attempt == 2:
            break
        k_fetch = min(max_k, max(k_fetch * 4, 1000))
    return out


def search_papers(
    query: str | None = None,
    filters: Mapping[str, Any] | None = None,
    limit: int = 20,
    *,
    conn: sqlite3.Connection | None = None,
    db_path: Path | None = None,
    paper_index_path: Path | None = None,
    embedder: Embedder | None = None,
    efsearch: int = 128,
    year_from: int | None = None,
    year_to: int | None = None,
    author: str | None = None,
    doi: str | None = None,
    pmcid: str | None = None,
    pmid: str | None = None,
    journal: str | None = None,
    types: Sequence[str] | str | None = None,
    exclude_types: Sequence[str] | str | None = None,
    mode: str = "auto",
    max_chars: int | None = None,
    result_warnings: list[str] | None = None,
    connect_db=None,
) -> list[dict[str, Any]]:
    """Stage-1 and/or metadata search over papers with optional filters.

    Args:
        query: Optional search query. When omitted or empty, returns papers
            matching `filters` ordered by publication year descending.
        filters: Optional mapping with keys `year_from`, `year_to`, `author`,
            `doi`, `pmcid`, `pmid`, `journal`.
        limit: Maximum number of papers to return.
        conn: Open SQLite connection (mutually optional with `db_path`).
        db_path: Path to SQLite database when `conn` is not supplied.
        paper_index_path: Optional path to Stage-1 FAISS index (`papers.faiss`).
        embedder: Optional Stage-1 paper embedder.
        efsearch: HNSW efSearch parameter when using Stage-1 FAISS.
        year_from, year_to, author, doi, pmcid, pmid, journal: Direct keyword
            equivalents of `filters` keys (override `filters` if both set).
        mode: `"auto"` (hybrid when paper index + embedder are available, else
            lexical), `"semantic"`, `"lexical"`, or `"hybrid"`.
        max_chars: Optional character cap across returned paper titles/abstracts.
        connect_db: Optional connection factory when opening `db_path`.

    Returns:
        List of paper dicts containing metadata, chunk counts, scores, and
        verifiable `citation_handle` strings.
    """
    norm_mode = (mode or "auto").strip().lower()
    if norm_mode not in VALID_PAPER_MODES:
        raise ValueError(f"Invalid mode={mode!r}; expected one of {VALID_PAPER_MODES}")
    if max_chars is not None and max_chars <= 0:
        raise ValueError("`max_chars` must be a positive integer.")
    if limit <= 0:
        return []

    merged_filters = _merge_filters(
        filters,
        year_from=year_from,
        year_to=year_to,
        author=author,
        doi=doi,
        pmcid=pmcid,
        pmid=pmid,
        journal=journal, types=types, exclude_types=exclude_types,
    )
    query_s = (query or "").strip()

    with _open_conn(conn, db_path, connect_db) as db:
        filter_clauses, filter_params = _build_paper_filter_sql(db, merged_filters, result_warnings=result_warnings)
        cols = table_columns(db, "papers")

        # Pure metadata listing when no query text is given
        if not query_s:
            where_sql = ("WHERE " + " AND ".join(filter_clauses)) if filter_clauses else ""
            order_sql = (
                "ORDER BY (p.year IS NULL) ASC, p.year DESC, p.id ASC"
                if "year" in cols
                else "ORDER BY p.id ASC"
            )
            params = dict(filter_params)
            params["limit"] = int(limit)
            select = _paper_select_sql(db, "p")
            rows = db.execute(
                f"SELECT {select} FROM papers p {where_sql} {order_sql} LIMIT :limit",
                params,
            ).fetchall()
            pids = [int(r[0]) for r in rows]
            counts = _chunk_counts_for_papers(db, pids)
            papers = [_row_to_paper_dict(r, chunk_count=counts.get(int(r[0]), 0)) for r in rows]
            _disambiguate_file_handles(db, papers)
            return _apply_max_chars_to_papers(papers, max_chars)

        stage1_mode = get_stage1_mode(db)
        can_semantic = (
            stage1_mode != "none"
            and paper_index_path is not None
            and Path(paper_index_path).is_file()
            and embedder is not None
        )

        if norm_mode == "semantic":
            if not can_semantic:
                raise ValueError(
                    "Semantic paper search requires an existing `paper_index_path`, "
                    "`embedder`, and a workspace with stage1_mode != 'none'."
                )
            hits = _semantic_paper_search(
                db,
                query_s,
                Path(paper_index_path),
                embedder,
                filter_clauses,
                filter_params,
                limit,
                efsearch=efsearch,
            )
            scores = {pid: sc for pid, sc in hits}
            papers = _fetch_papers_by_ids(db, [pid for pid, _ in hits], scores)
            return _apply_max_chars_to_papers(papers, max_chars)

        if norm_mode == "lexical" or (norm_mode == "auto" and not can_semantic):
            hits = _lexical_paper_search(db, query_s, filter_clauses, filter_params, limit)
            scores = {pid: sc for pid, sc in hits}
            papers = _fetch_papers_by_ids(db, [pid for pid, _ in hits], scores)
            return _apply_max_chars_to_papers(papers, max_chars)

        # Hybrid (or auto when semantic is available)
        if not can_semantic:
            if norm_mode == "hybrid":
                raise ValueError(
                    "Hybrid paper search requires an existing `paper_index_path`, "
                    "`embedder`, and a workspace with stage1_mode != 'none'."
                )
            hits = _lexical_paper_search(db, query_s, filter_clauses, filter_params, limit)
            scores = {pid: sc for pid, sc in hits}
            papers = _fetch_papers_by_ids(db, [pid for pid, _ in hits], scores)
            return _apply_max_chars_to_papers(papers, max_chars)

        # Without filters, the lexical half reranks a semantic shortlist instead of
        # scanning every paper (seconds per 100k papers); `mode="lexical"` searches
        # them all. Filters already bound the scan, and a narrow one (an author) may
        # match no paper among the query's nearest neighbours.
        pool = max(limit * 3, 50)
        sem_hits = _semantic_paper_search(
            db,
            query_s,
            Path(paper_index_path),
            embedder,
            filter_clauses,
            filter_params,
            max(pool, _HYBRID_PAPER_SHORTLIST),
            efsearch=efsearch,
        )
        lex_hits = _lexical_paper_search(
            db,
            query_s,
            filter_clauses,
            filter_params,
            pool,
            paper_ids=None if filter_clauses else {pid for pid, _ in sem_hits},
        )

        rrf: dict[int, float] = {}
        for rank, (pid, _) in enumerate(sem_hits):
            rrf[pid] = rrf.get(pid, 0.0) + 1.0 / (_K_RRF + rank + 1)
        for rank, (pid, _) in enumerate(lex_hits):
            rrf[pid] = rrf.get(pid, 0.0) + 1.0 / (_K_RRF + rank + 1)

        ranked_pids = [
            pid for pid, _ in sorted(rrf.items(), key=lambda kv: (-kv[1], kv[0]))[:limit]
        ]
        scores = {pid: round(rrf[pid], 6) for pid in ranked_pids}
        papers = _fetch_papers_by_ids(db, ranked_pids, scores)
        return _apply_max_chars_to_papers(papers, max_chars)


# ---------------------------------------------------------------------------
# 2. search_passages
# ---------------------------------------------------------------------------


def _fetch_passages_by_ids(
    conn: sqlite3.Connection,
    chunk_ids: Sequence[int],
    *,
    scores: Mapping[int, float] | None = None,
    match_types: Mapping[int, str] | None = None,
) -> list[dict[str, Any]]:
    if not chunk_ids:
        return []
    p_cols = optional_paper_columns(conn, alias="p")
    c_cols = optional_chunk_columns(conn, alias="c")
    rowmap: dict[int, tuple[Any, ...]] = {}
    for i in range(0, len(chunk_ids), 500):
        batch = list(chunk_ids[i : i + 500])
        marks = ",".join("?" for _ in batch)
        rows = conn.execute(
            f"""
            SELECT c.id, c.paper_id, c.ord, c.text, {c_cols['section']}, {c_cols['page']},
                   p.title, p.pmid, p.pmcid,
                   {p_cols['doi']}, {p_cols['year']}, {p_cols['authors']}, {p_cols['journal']},
                   {p_cols['source_path']}, {p_cols['doc_id']},
                   {p_cols['article_type']}, {p_cols['publication_types']}, {p_cols['retracted']}
            FROM chunks c
            JOIN papers p ON p.id = c.paper_id
            WHERE c.id IN ({marks})
            """,
            batch,
        ).fetchall()
        for row in rows:
            rowmap[int(row[0])] = row

    out: list[dict[str, Any]] = []
    for cid in chunk_ids:
        row = rowmap.get(int(cid))
        if row is None:
            continue
        chunk_id = int(row[0])
        paper_id = int(row[1])
        ord_i = int(row[2])
        text = row[3] or ""
        section = row[4]
        page = int(row[5]) if row[5] is not None else None
        title = row[6] or ""
        pmid = row[7] or ""
        pmcid = row[8] or ""
        doi = row[9]
        year = int(row[10]) if row[10] is not None else None
        authors = row[11]
        journal = row[12]
        source_path = row[13]
        out.append(
            {
                "chunk_id": chunk_id,
                "id": chunk_id,
                "paper_id": paper_id,
                "ord": ord_i,
                "text": text,
                "section": section,
                "page": page,
                "score": (
                    float(scores[chunk_id]) if scores is not None and chunk_id in scores else 0.0
                ),
                "match_type": (
                    match_types.get(chunk_id, "exact") if match_types is not None else "exact"
                ),
                "paper_title": title,
                **_type_fields(*row[15:18]),
                "pmid": pmid,
                "pmcid": pmcid,
                "doi": doi,
                "year": year,
                "authors": authors,
                "journal": journal,
                "source_path": source_path,
                "citation_handle": format_citation_handle(
                    paper_id,
                    ord_i,
                    pmcid=pmcid,
                    pmid=pmid,
                    doi=doi,
                    source_path=source_path,
                    page=page,
                ),
            }
        )
    _disambiguate_file_handles(conn, out)
    for passage in out:
        passage["evidence_handle"] = evidence_handle(
            passage["citation_handle"],
            passage["ord"],
            passage["text"],
            source_digest(
                rowmap[passage["chunk_id"]][14],
                passage["doi"],
                passage["source_path"],
                passage["paper_title"],
            ),
        )
    return out


def _exact_passage_search(
    conn: sqlite3.Connection,
    query: str,
    *,
    requested_sections: Sequence[str],
    filter_clauses: list[str],
    filter_params: dict[str, Any],
    limit: int,
    per_paper_cap: int = 0,
    paper_ids: Collection[int] | None = None,
) -> list[tuple[int, int, float]]:
    """Return list of `(chunk_id, paper_id, score)` via FTS5 (when synced) or exact SQLite scan.

    `paper_ids`, when given, limits the search to those papers (the Stage-1 shortlist in
    hybrid mode), so the scan reads only their chunks through `chunks(paper_id, ord)`.
    """
    terms = extract_exact_terms(query)
    if not terms:
        return []
    if paper_ids is not None and not paper_ids:
        return []

    sec_clauses, sec_params = _build_section_filter_sql(conn, requested_sections, alias="c")
    if paper_ids is not None:
        # Integers from our own shortlist, so they can be inlined safely.
        sec_clauses = [
            "c.paper_id IN (" + ",".join(str(int(pid)) for pid in sorted(paper_ids)) + ")",
            *sec_clauses,
        ]
    params = dict(filter_params)
    params.update(sec_params)

    scan_limit = max(limit * 20, 500)
    params["scan_limit"] = scan_limit

    rows: list[tuple[Any, ...]] | None = None

    if _has_synced_chunks_fts(conn):
        fts_expr = _fts5_query_expr(terms)
        if fts_expr:
            fts_params = dict(params)
            fts_params["fts_q"] = fts_expr
            extra_where = list(filter_clauses) + list(sec_clauses)
            extra_sql = ("AND " + " AND ".join(extra_where)) if extra_where else ""
            try:
                fts_rows = conn.execute(
                    f"""
                    SELECT c.id, c.paper_id, c.text, p.title
                    FROM chunks_fts
                    JOIN chunks c ON c.id = chunks_fts.rowid
                    JOIN papers p ON p.id = c.paper_id
                    WHERE chunks_fts MATCH :fts_q {extra_sql}
                    ORDER BY bm25(chunks_fts) ASC, c.id ASC
                    LIMIT :scan_limit
                    """,
                    fts_params,
                ).fetchall()
                # If a hyphenated/non-ASCII term returned no FTS5 matches (e.g. Unicode
                # dash variants such as SHP–2), fall through to Unicode-normalizing scan.
                if fts_rows or not any("-" in t or not t.isascii() for t in terms):
                    rows = fts_rows
            except sqlite3.OperationalError:
                rows = None

    if rows is None:
        match_exprs: list[str] = []
        title_exprs: list[str] = []
        for idx, term in enumerate(terms):
            key = f"et_{idx}"
            params[key] = term
            match_exprs.append(f"litkit_exact_match(c.text, :{key})")
            title_exprs.append(f"litkit_exact_match(COALESCE(p.title, ''), :{key})")

        where_parts = list(filter_clauses) + list(sec_clauses)
        where_parts.append("(" + " OR ".join(match_exprs) + ")")
        where_sql = "WHERE " + " AND ".join(where_parts)
        score_sum_sql = " + ".join(match_exprs)
        title_sum_sql = " + ".join(title_exprs)

        rows = conn.execute(
            f"""
            SELECT c.id, c.paper_id, c.text, p.title
            FROM chunks c
            JOIN papers p ON p.id = c.paper_id
            {where_sql}
            ORDER BY ({score_sum_sql}) DESC, ({title_sum_sql}) DESC, c.id ASC
            LIMIT :scan_limit
            """,
            params,
        ).fetchall()

    scored: list[tuple[int, float, int, int]] = []
    for cid, pid, text, title in rows:
        matched, score = _score_exact_text(text or "", terms, title=title or "")
        if matched > 0:
            scored.append((matched, score, int(cid), int(pid)))

    scored.sort(key=lambda item: (-item[0], -item[1], item[2]))

    if per_paper_cap > 0:
        paper_by_chunk = {cid: pid for _, _, cid, pid in scored}
        capped = cap_chunks_per_paper(
            [cid for _, _, cid, _ in scored], paper_by_chunk, per_paper_cap
        )
        keep = set(capped)
        scored = [item for item in scored if item[2] in keep]

    return [(cid, pid, score) for _, score, cid, pid in scored[:limit]]


def _semantic_passage_search(
    conn: sqlite3.Connection,
    query: str,
    *,
    db_path: Path | None,
    paper_index_path: Path | None,
    chunk_index_path: Path,
    paper_embedder: Embedder | None,
    chunk_embedder: Embedder,
    requested_sections: Sequence[str],
    filter_clauses: list[str],
    filter_params: dict[str, Any],
    limit: int,
    top_papers: int = 500,
    overshoot: int = 20,
    efsearch: int = 128,
    nprobe: int | None = None,
    min_chunks_per_paper: float | None = None,
    per_paper_cap: int = 0,
    connect_db=None,
) -> tuple[list[tuple[int, int, float]], set[int] | None]:
    """Return `(chunk_id, paper_id, cosine_score)` hits from two-stage semantic ANN.

    Also returns the Stage-1 shortlist the hits were restricted to, or None when no
    shortlist was applied (no paper index, stage1_mode 'none', sparse shortlist, or
    metadata filters, which already restrict both halves of a hybrid search).
    """
    import faiss

    from litkit.retrieval.search import faiss_search
    from litkit.retrieval.stages import shortlist_papers

    stage1_mode = get_stage1_mode(conn)

    filtered_papers: set[int] | None = None
    if filter_clauses:
        where_sql = "WHERE " + " AND ".join(filter_clauses)
        filtered_papers = {
            int(row[0])
            for row in conn.execute(
                f"SELECT p.id FROM papers p {where_sql}", filter_params
            ).fetchall()
        }
        if not filtered_papers:
            return [], None

    cand: set[int] | None = filtered_papers
    shortlisted: set[int] | None = None
    if (
        cand is None
        and stage1_mode != "none"
        and paper_index_path is not None
        and Path(paper_index_path).is_file()
        and top_papers > 0
    ):
        eff_paper_embedder = chunk_embedder if stage1_mode == "mpnet" else paper_embedder
        try:
            shortlist = shortlist_papers(
                query,
                top_papers,
                paper_index_path=Path(paper_index_path),
                embedder=eff_paper_embedder,
                efsearch=efsearch,
            )
        except ValueError:
            shortlist = []
        if shortlist:
            thr = float(min_chunks_per_paper) if min_chunks_per_paper is not None else 2.0
            total_chunks = 0
            for i in range(0, len(shortlist), 500):
                batch = shortlist[i : i + 500]
                marks = ",".join("?" for _ in batch)
                total_chunks += int(
                    conn.execute(
                        f"SELECT COUNT(*) FROM chunks WHERE paper_id IN ({marks})", batch
                    ).fetchone()[0]
                )
            avg_c = total_chunks / len(shortlist)
            if avg_c >= thr:
                cand = shortlisted = set(shortlist)

    q = chunk_embedder.encode([query]).astype("float32", copy=False)
    faiss.normalize_L2(q)

    c_cols = optional_chunk_columns(conn, alias="c")
    has_section_col = "section" in table_columns(conn, "chunks")
    if requested_sections and not has_section_col:
        return [], shortlisted

    def _lookup_chunk_meta(chunk_ids: list[int]) -> dict[int, tuple[int, str | None]]:
        meta_map: dict[int, tuple[int, str | None]] = {}
        for i in range(0, len(chunk_ids), 500):
            batch = chunk_ids[i : i + 500]
            marks = ",".join("?" for _ in batch)
            for cid, pid, sec in conn.execute(
                f"SELECT c.id, c.paper_id, {c_cols['section']} FROM chunks c WHERE c.id IN ({marks})",
                batch,
            ).fetchall():
                meta_map[int(cid)] = (int(pid), sec)
        return meta_map

    K = max(limit * overshoot, 100)
    if requested_sections or filtered_papers is not None:
        K = max(K, limit * 40, 250)

    selected: list[tuple[int, int, float]] = []
    seen_cids: set[int] = set()
    paper_counts: Counter[int] = Counter()
    max_k = 10000

    for attempt in range(3):
        ids, dists, _ = faiss_search(Path(chunk_index_path), q, K, nprobe=nprobe)
        if not ids:
            break
        new_pairs = [
            (int(cid), float(dist))
            for cid, dist in zip(ids, dists, strict=True)
            if int(cid) not in seen_cids
        ]
        if not new_pairs:
            break
        meta_map = _lookup_chunk_meta([cid for cid, _ in new_pairs])
        for cid, dist in new_pairs:
            seen_cids.add(cid)
            info = meta_map.get(cid)
            if info is None:
                continue
            pid, sec = info
            if cand is not None and pid not in cand:
                continue
            if requested_sections and not _section_matches(sec, requested_sections):
                continue
            if per_paper_cap > 0 and paper_counts[pid] >= per_paper_cap:
                continue
            selected.append((cid, pid, dist))
            paper_counts[pid] += 1
            if len(selected) >= limit:
                return selected, shortlisted
        if len(ids) < K or K >= max_k or attempt == 2:
            break
        K = min(K * 2, max_k)

    return selected, shortlisted


def search_passages(
    query: str,
    *,
    mode: str = "hybrid",
    section: str | Sequence[str] | None = None,
    limit: int = 10,
    max_chars: int | None = None,
    conn: sqlite3.Connection | None = None,
    db_path: Path | None = None,
    paper_index_path: Path | None = None,
    chunk_index_path: Path | None = None,
    paper_embedder: Embedder | None = None,
    chunk_embedder: Embedder | None = None,
    top_papers: int = 500,
    overshoot: int = 20,
    efsearch: int = 128,
    nprobe: int | None = None,
    min_chunks_per_paper: float | None = None,
    per_paper_cap: int = 0,
    filters: Mapping[str, Any] | None = None,
    year_from: int | None = None,
    year_to: int | None = None,
    author: str | None = None,
    doi: str | None = None,
    pmcid: str | None = None,
    pmid: str | None = None,
    journal: str | None = None,
    types: Sequence[str] | str | None = None,
    exclude_types: Sequence[str] | str | None = None,
    result_warnings: list[str] | None = None,
    connect_db=None,
) -> list[dict[str, Any]]:
    """Search passages using `"hybrid"`, `"semantic"`, or `"exact"` retrieval.

    Args:
        query: Search text or exact tokens (e.g. `G12C`, `SOS1`, `SHP-2`, `k_off`, `Kd`).
        mode: `"hybrid"` (RRF fusion of semantic + exact; the exact half searches the
            Stage-1 paper shortlist when one is used), `"semantic"` (pure FAISS), or
            `"exact"` (SQLite / FTS5 exact token & phrase search over every passage;
            no FAISS required).
        section: Optional section name (or list of names) to filter by
            (e.g., `"Methods"`, `"Results"`, `"Table 2"`).
        limit: Maximum number of passages to return.
        max_chars: Optional total text character cap across returned passages.
        conn: Open SQLite connection (mutually optional with `db_path`).
        db_path: Path to SQLite database when `conn` is not supplied.
        paper_index_path: Optional path to Stage-1 `papers.faiss`.
        chunk_index_path: Path to Stage-2 `chunks.faiss` (required for semantic/hybrid).
        paper_embedder: Optional Stage-1 paper embedder.
        chunk_embedder: Stage-2 chunk embedder (required for semantic/hybrid).
        top_papers: Stage-1 paper shortlist size.
        overshoot: Stage-2 ANN overshoot multiplier.
        efsearch: HNSW efSearch parameter.
        nprobe: IVF nprobe parameter.
        min_chunks_per_paper: Sparsity fallback threshold.
        per_paper_cap: Maximum passages returned from the same paper (0 = unlimited).
        filters: Optional paper metadata filter mapping.
        year_from, year_to, author, doi, pmcid, pmid, journal: Direct paper metadata filters.
        connect_db: Optional connection factory when opening `db_path`.

    Returns:
        List of passage dicts with text, metadata, `score`, `match_type`, and
        `citation_handle`.
    """
    norm_mode = (mode or "hybrid").strip().lower()
    if norm_mode not in VALID_PASSAGE_MODES:
        raise ValueError(f"Invalid mode={mode!r}; expected one of {VALID_PASSAGE_MODES}")
    if max_chars is not None and max_chars <= 0:
        raise ValueError("`max_chars` must be a positive integer.")
    if limit <= 0 or not (query or "").strip():
        return []

    requested_sections = _normalize_sections_arg(section)
    merged_filters = _merge_filters(
        filters,
        year_from=year_from,
        year_to=year_to,
        author=author,
        doi=doi,
        pmcid=pmcid,
        pmid=pmid,
        journal=journal, types=types, exclude_types=exclude_types,
    )

    with _open_conn(conn, db_path, connect_db) as db:
        filter_clauses, filter_params = _build_paper_filter_sql(db, merged_filters, result_warnings=result_warnings)

        if norm_mode == "exact":
            exact_hits = _exact_passage_search(
                db,
                query,
                requested_sections=requested_sections,
                filter_clauses=filter_clauses,
                filter_params=filter_params,
                limit=limit,
                per_paper_cap=per_paper_cap,
            )
            scores = {cid: score for cid, _, score in exact_hits}
            types = {cid: "exact" for cid, _, _ in exact_hits}
            passages = _fetch_passages_by_ids(
                db, [cid for cid, _, _ in exact_hits], scores=scores, match_types=types
            )
            return _apply_max_chars_to_passages(passages, max_chars)

        if chunk_index_path is None or chunk_embedder is None:
            raise ValueError(
                f"Passage search mode={norm_mode!r} requires `chunk_index_path` and `chunk_embedder`."
            )
        if not Path(chunk_index_path).is_file():
            raise FileNotFoundError(f"Chunk index not found: {chunk_index_path}")

        if norm_mode == "semantic":
            sem_hits, _ = _semantic_passage_search(
                db,
                query,
                db_path=db_path,
                paper_index_path=paper_index_path,
                chunk_index_path=Path(chunk_index_path),
                paper_embedder=paper_embedder,
                chunk_embedder=chunk_embedder,
                requested_sections=requested_sections,
                filter_clauses=filter_clauses,
                filter_params=filter_params,
                limit=limit,
                top_papers=top_papers,
                overshoot=overshoot,
                efsearch=efsearch,
                nprobe=nprobe,
                min_chunks_per_paper=min_chunks_per_paper,
                per_paper_cap=per_paper_cap,
                connect_db=connect_db,
            )
            scores = {cid: score for cid, _, score in sem_hits}
            types = {cid: "semantic" for cid, _, _ in sem_hits}
            passages = _fetch_passages_by_ids(
                db, [cid for cid, _, _ in sem_hits], scores=scores, match_types=types
            )
            return _apply_max_chars_to_passages(passages, max_chars)

        # Hybrid: fuse semantic and exact rankings via Reciprocal Rank Fusion. The exact
        # half searches the same Stage-1 shortlist as the semantic half, as the main
        # query's lexical search does; `mode="exact"` searches every passage.
        pool = max(limit * 3, 50)
        sem_hits, shortlisted = _semantic_passage_search(
            db,
            query,
            db_path=db_path,
            paper_index_path=paper_index_path,
            chunk_index_path=Path(chunk_index_path),
            paper_embedder=paper_embedder,
            chunk_embedder=chunk_embedder,
            requested_sections=requested_sections,
            filter_clauses=filter_clauses,
            filter_params=filter_params,
            limit=pool,
            top_papers=top_papers,
            overshoot=overshoot,
            efsearch=efsearch,
            nprobe=nprobe,
            min_chunks_per_paper=min_chunks_per_paper,
            per_paper_cap=0,
            connect_db=connect_db,
        )
        exact_hits = _exact_passage_search(
            db,
            query,
            requested_sections=requested_sections,
            filter_clauses=filter_clauses,
            filter_params=filter_params,
            limit=pool,
            per_paper_cap=0,
            paper_ids=shortlisted,
        )

        rrf: dict[int, float] = {}
        paper_by_chunk: dict[int, int] = {}
        sem_set: set[int] = set()
        exact_set: set[int] = set()

        for rank, (cid, pid, _) in enumerate(sem_hits):
            sem_set.add(cid)
            paper_by_chunk[cid] = pid
            rrf[cid] = rrf.get(cid, 0.0) + 1.0 / (_K_RRF + rank + 1)

        for rank, (cid, pid, _) in enumerate(exact_hits):
            exact_set.add(cid)
            paper_by_chunk[cid] = pid
            rrf[cid] = rrf.get(cid, 0.0) + 1.0 / (_K_RRF + rank + 1)

        ranked_cids = [cid for cid, _ in sorted(rrf.items(), key=lambda kv: (-kv[1], kv[0]))]
        if per_paper_cap > 0:
            ranked_cids = cap_chunks_per_paper(ranked_cids, paper_by_chunk, per_paper_cap)
        ranked_cids = ranked_cids[:limit]

        scores = {cid: round(rrf[cid], 6) for cid in ranked_cids}
        types = {
            cid: (
                "hybrid"
                if (cid in sem_set and cid in exact_set)
                else ("exact" if cid in exact_set else "semantic")
            )
            for cid in ranked_cids
        }
        passages = _fetch_passages_by_ids(db, ranked_cids, scores=scores, match_types=types)
        return _apply_max_chars_to_passages(passages, max_chars)


# ---------------------------------------------------------------------------
# 3. get_chunk_context
# ---------------------------------------------------------------------------


def get_chunk_context(
    paper_id: int | str,
    ord: int,
    window: int = 2,
    *,
    conn: sqlite3.Connection | None = None,
    db_path: Path | None = None,
    max_chars: int | None = None,
    connect_db=None,
) -> dict[str, Any] | None:
    """Fetch neighboring chunks `[ord - window .. ord + window]` using `chunks(paper_id, ord)`.

    Args:
        paper_id: Integer `papers.id` or any paper identifier accepted by `get_paper()`.
        ord: Target chunk ordinal within the paper.
        window: Number of neighboring chunks to include before and after `ord` (default 2).
        conn: Open SQLite connection (mutually optional with `db_path`).
        db_path: Path to SQLite database when `conn` is not supplied.
        max_chars: Optional total text character cap (always prioritizes the target chunk,
            then expands outward to nearest neighbors).
        connect_db: Optional connection factory when opening `db_path`.

    Returns:
        Dict with paper metadata, window bounds (`has_prev`, `has_next`), and ordered
        `chunks` list, or `None` if the paper or target `(paper_id, ord)` does not exist.
    """
    if window < 0:
        raise ValueError("`window` must be >= 0.")
    if max_chars is not None and max_chars <= 0:
        raise ValueError("`max_chars` must be a positive integer.")

    target_ord = int(ord)
    lo = target_ord - int(window)
    hi = target_ord + int(window)

    with (
        _open_conn(conn, db_path, connect_db) as db,
        _checked_paper_row(db, paper_id, target_ord) as paper_row,
    ):
        if paper_row is None:
            return None

        resolved_pid = int(paper_row[0])
        c_cols = optional_chunk_columns(db, alias="c")
        rows = db.execute(
            f"""
            SELECT c.id, c.paper_id, c.ord, c.text, {c_cols['section']}, {c_cols['page']}
            FROM chunks c
            WHERE c.paper_id = ? AND c.ord BETWEEN ? AND ?
            ORDER BY c.ord ASC, c.id ASC
            """,
            (resolved_pid, lo, hi),
        ).fetchall()

        if not rows or not any(int(r[2]) == target_ord for r in rows):
            return None

        bounds = db.execute(
            "SELECT MIN(ord), MAX(ord) FROM chunks WHERE paper_id = ?",
            (resolved_pid,),
        ).fetchone()
        min_ord = int(bounds[0]) if bounds and bounds[0] is not None else None
        max_ord = int(bounds[1]) if bounds and bounds[1] is not None else None

        pmid = paper_row[2] or ""
        pmcid = paper_row[3] or ""
        doi = paper_row[4]
        title = paper_row[5] or ""
        year = int(paper_row[7]) if paper_row[7] is not None else None
        authors = paper_row[8]
        journal = paper_row[9]
        paper = _row_to_paper_dict(paper_row, chunk_count=len(rows))
        _disambiguate_file_handles(db, [paper])
        source_path = paper["source_path"] if paper["citation_handle"].startswith("file:") else None

        chunks: list[dict[str, Any]] = []
        for cid, pid, ord_i, text, section, page in rows:
            page_i = int(page) if page is not None else None
            chunks.append(
                {
                    "chunk_id": int(cid),
                    "id": int(cid),
                    "paper_id": int(pid),
                    "ord": int(ord_i),
                    "text": text or "",
                    "section": section,
                    "page": page_i,
                    "is_target": int(ord_i) == target_ord,
                    "citation_handle": format_citation_handle(
                        int(pid),
                        int(ord_i),
                        pmcid=pmcid,
                        pmid=pmid,
                        doi=doi,
                        source_path=source_path,
                        page=page_i,
                    ),
                }
            )

        source = source_digest(paper["doc_id"], paper["doi"], paper["source_path"], paper["title"])
        for chunk in chunks:
            chunk["evidence_handle"] = evidence_handle(
                chunk["citation_handle"], chunk["ord"], chunk["text"], source
            )

        truncated = False
        if max_chars is not None:
            # Expand outward from the target chunk so the target is always kept first.
            ordered_by_distance = sorted(
                chunks,
                key=lambda ch: (abs(ch["ord"] - target_ord), 0 if ch["ord"] < target_ord else 1),
            )
            kept: list[dict[str, Any]] = []
            used = 0
            for idx, ch in enumerate(ordered_by_distance):
                tlen = len(ch["text"])
                if idx == 0 and tlen > max_chars:
                    clipped = dict(ch)
                    clipped["text"] = _truncate_text(ch["text"], max_chars)
                    clipped["truncated"] = True
                    kept.append(clipped)
                    truncated = True
                    break
                if used + tlen > max_chars:
                    truncated = True
                    continue
                kept.append(ch)
                used += tlen
            kept.sort(key=lambda ch: (ch["ord"], ch["chunk_id"]))
            chunks = kept

        shown_min = chunks[0]["ord"]
        shown_max = chunks[-1]["ord"]
        result: dict[str, Any] = {
            "paper_id": resolved_pid,
            "pmcid": pmcid,
            "pmid": pmid,
            "doi": doi,
            "title": title,
            "year": year,
            "authors": authors,
            "journal": journal,
            **_type_fields(*paper_row[11:14]),
            "source_path": paper["source_path"],
            "citation_handle": paper["citation_handle"],
            "target_ord": target_ord,
            "window": int(window),
            "min_ord": min_ord,
            "max_ord": max_ord,
            "has_prev": min_ord is not None and shown_min > min_ord,
            "has_next": max_ord is not None and shown_max < max_ord,
            "chunks": chunks,
        }
        if truncated:
            result["truncated"] = True
        return result


# ---------------------------------------------------------------------------
# 4. get_paper
# ---------------------------------------------------------------------------


def get_paper(
    identifier: int | str,
    sections: Sequence[str] | str | None = None,
    include_tables: bool = True,
    *,
    conn: sqlite3.Connection | None = None,
    db_path: Path | None = None,
    limit: int | None = None,
    max_chars: int | None = None,
    connect_db=None,
) -> dict[str, Any] | None:
    """Retrieve full metadata, abstract, and ordered chunks/sections for a paper.

    Args:
        identifier: Paper lookup key — `paper_id`, `pmcid`, `pmid`, `doi`, `source_path`,
            `doc_id`, or a prefixed citation handle (e.g. `pmcid:PMC100001`).
        sections: Optional section name or sequence of section names to include
            (case-insensitive match, e.g. `"Methods"` or `["Methods", "Results"]`).
        include_tables: If False, exclude table chunks (default True).
        conn: Open SQLite connection (mutually optional with `db_path`).
        db_path: Path to SQLite database when `conn` is not supplied.
        limit: Optional maximum number of chunks to return.
        max_chars: Optional total text character cap across returned chunks.
        connect_db: Optional connection factory when opening `db_path`.

    Returns:
        Dict with full paper metadata, `available_sections`, and ordered `chunks`,
        or `None` if no matching paper exists.
    """
    if max_chars is not None and max_chars <= 0:
        raise ValueError("`max_chars` must be a positive integer.")
    if limit is not None and limit < 0:
        raise ValueError("`limit` must be >= 0.")

    requested_sections = _normalize_sections_arg(sections)

    with (
        _open_conn(conn, db_path, connect_db) as db,
        _checked_paper_row(db, identifier) as paper_row,
    ):
        if paper_row is None:
            return None

        resolved_pid = int(paper_row[0])
        c_cols = optional_chunk_columns(db, alias="c")
        rows = db.execute(
            f"""
            SELECT c.id, c.paper_id, c.ord, c.text, {c_cols['section']}, {c_cols['page']}
            FROM chunks c
            WHERE c.paper_id = ?
            ORDER BY c.ord ASC, c.id ASC
            """,
            (resolved_pid,),
        ).fetchall()

        pmid = paper_row[2] or ""
        pmcid = paper_row[3] or ""
        doi = paper_row[4]
        paper = _row_to_paper_dict(paper_row, chunk_count=len(rows))
        _disambiguate_file_handles(db, [paper])
        source_path = paper["source_path"] if paper["citation_handle"].startswith("file:") else None

        available_sections: list[str] = []
        seen_sections: set[str] = set()
        chunks: list[dict[str, Any]] = []

        for cid, pid, ord_i, text, section, page in rows:
            if section and section not in seen_sections:
                seen_sections.add(section)
                available_sections.append(section)

            is_table = _is_table_chunk(section, text or "")
            if not include_tables and is_table:
                continue
            if requested_sections and not _section_matches(section, requested_sections):
                continue

            page_i = int(page) if page is not None else None
            chunks.append(
                {
                    "chunk_id": int(cid),
                    "id": int(cid),
                    "paper_id": int(pid),
                    "ord": int(ord_i),
                    "text": text or "",
                    "section": section,
                    "page": page_i,
                    "is_table": is_table,
                    "citation_handle": format_citation_handle(
                        int(pid),
                        int(ord_i),
                        pmcid=pmcid,
                        pmid=pmid,
                        doi=doi,
                        source_path=source_path,
                        page=page_i,
                    ),
                }
            )

        source = source_digest(paper["doc_id"], paper["doi"], paper["source_path"], paper["title"])
        for chunk in chunks:
            chunk["evidence_handle"] = evidence_handle(
                chunk["citation_handle"], chunk["ord"], chunk["text"], source
            )

        truncated = False
        if limit is not None and len(chunks) > limit:
            chunks = chunks[:limit]
            truncated = True
        if max_chars is not None:
            before_count = len(chunks)
            before_lens = [len(c["text"]) for c in chunks]
            chunks = _apply_max_chars_to_passages(chunks, max_chars)
            if len(chunks) < before_count or any(
                len(c["text"]) < bl for c, bl in zip(chunks, before_lens, strict=False)
            ):
                truncated = True

        paper.pop("score", None)
        paper["available_sections"] = available_sections
        paper["chunks"] = chunks
        if truncated:
            paper["truncated"] = True
        return paper


__all__ = [
    "AmbiguousIdentifierError",
    "VALID_PAPER_MODES",
    "VALID_PASSAGE_MODES",
    "build_chunks_fts",
    "extract_exact_terms",
    "format_citation_handle",
    "format_paper_handle",
    "get_chunk_context",
    "get_paper",
    "search_papers",
    "search_passages",
]
