"""ingest.ingest — TAR-only ingest helpers for PubMed Central Open Access (PMC-OA) NXML.

This module provides small, dependency-light utilities for reading article
metadata and body text from JATS/NXML contained inside tar
archives (.tar, .tar.gz/.tgz, .tar.bz2/.tbz2, .tar.xz/.txz). It also includes
a simple paragraph packer for turning body text into chunk-sized strings.

Highlights
----------
- Defensive XML parsing via lxml (recovery on; DTD/network/entity resolution off).
- Streaming tar access that skips unreadable shards with a warning.
- Generators that yield member names or (TarInfo, fileobj) pairs; file objects
  are safely closed even on early loop exit.
- Normalized output structure described by `ArticleMeta` (TypedDict).

Public API
----------
Constants:
    CHUNK_TARGET_CHARS, BODY_MIN_CHARS, CHUNK_OVERLAP_CHARS

XML parsing:
    parse_jats(tree), parse_pubmed(tree), parse_xml_fileobj(fobj)

Chunking:
    pack_paragraphs(paras, max_chars=..., min_chars=..., overlap_chars=...)

TAR helpers:
    iter_tar_paths(tar_dir=None, manifest=None)
    iter_tar_xml_member_names(tar_path, exts=...)
    count_tar_xml_members(tar_path, exts=...)
    iter_tar_xml_streams(tar_path, exts=...)

Notes:
-----
- Unreadable archives are skipped and logged at WARNING level.
- These helpers do not mutate inputs and avoid loading entire archives into
  memory when possible.
- Intended to be composed by higher-level ingest pipelines; no global state.
"""

from __future__ import annotations

import gzip
import hashlib
import io
import logging
import re
import tarfile
import threading
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import closing, contextmanager
from pathlib import Path, PureWindowsPath
from types import SimpleNamespace
from typing import IO, Any, NotRequired, TypedDict

from lxml import etree

logger = logging.getLogger(__name__)

# Local defaults kept to avoid new coupling; callers usually pass explicit values.
CHUNK_TARGET_CHARS = 1200
BODY_MIN_CHARS = 300
CHUNK_OVERLAP_CHARS = 200
DEFAULT_MAX_FIGURE_CHARS = 4000
DEFAULT_MAX_TABLE_CHARS = 4000
SMALL_FORMULA_MAX_CHARS = 300

# Ingest XML and JATS/NXML files
_XML_EXTS = (".nxml", ".xml")
_TAR_EXTS = (".tar", ".tar.gz", ".tgz", ".tar.bz2", ".tbz2", ".tar.xz", ".txz", ".xml.gz")

_PAGE_LABEL_RE = re.compile(r"[1-9][0-9]{0,8}")
_YEAR_RE = re.compile(r"\b(1\d{3}|2\d{3})\b")
_TEX_DOCUMENT_RE = re.compile(r"\\begin\{document\}(.*?)\\end\{document\}", re.DOTALL)
_TEX_ENV_RE = re.compile(r"^\\begin\{[a-zA-Z*]+\}.*\\end\{[a-zA-Z*]+\}$", re.DOTALL)
_BLOCK_TAGS = frozenset(
    {
        "p",
        "sec",
        "title",
        "list",
        "list-item",
        "def-list",
        "def-item",
        "disp-quote",
        "disp-formula",
        "break",
        "label",
    }
)
_FLOAT_TAGS = frozenset({"fig", "table-wrap", "table-wrap-group"})
_CLOSING_PUNCT = frozenset(".,;:!?)]}")
_MAX_COLSPAN = 16


class ArticleMeta(TypedDict):
    """Normalized metadata for a single article extracted from JATS or PubMed XML.

    Keys
    ----
    pmid : str
        PubMed identifier (empty string if unavailable).
    pmcid : str
        PubMed Central identifier (e.g., "PMC123456"; empty string if unavailable).
    title : str
        Article title; empty string if missing.
    abstract : str
        Abstract text with whitespace normalized; empty string if missing.
    paragraphs : list[str]
        Nonempty, whitespace-normalized body paragraphs in document order,
        optionally including figure captions and tables.
    """

    pmid: str
    pmcid: str
    title: str
    abstract: str
    paragraphs: list[str]
    text_source: NotRequired[str]
    source_path: NotRequired[str]
    license: NotRequired[str]
    license_url: NotRequired[str]
    article_type: NotRequired[str]
    publication_types: NotRequired[list[str]]
    retracted: NotRequired[bool]
    references: NotRequired[list[dict[str, str]]]
    paragraph_citations: NotRequired[dict[int, list[tuple[int, int, str]]]]
    abstract_citations: NotRequired[list[tuple[int, int, str]]]
    figure_paragraphs: NotRequired[list[int]]
    paragraph_pages: NotRequired[list[int | None]]
    paragraph_sections: NotRequired[list[str | None]]
    doi: NotRequired[str]
    year: NotRequired[int | None]
    authors: NotRequired[str]
    journal: NotRequired[str]


@contextmanager
def _open_tar_safely(tar_path: str | Path):
    """Open a tar (any compression). Yields None if unreadable and then logs a warning."""
    try:
        tf = tarfile.open(str(tar_path), mode="r:*")
    except (tarfile.TarError, OSError, EOFError) as e:
        logger.warning("[tar] skipping unreadable shard %s: %s", tar_path, e)
        yield None
        return
    try:
        yield tf
    finally:
        try:
            tf.close()
        except Exception:
            pass


# -------------------------------
# Text + XML parsers
# -------------------------------
def _localname(tag: Any) -> str:
    """Return XML local tag name without namespace, or '' for comments/PIs."""
    if not isinstance(tag, str):
        return ""
    if tag and tag[0] == "{":
        return tag.partition("}")[2]
    return tag


def _txt(node: Any) -> str:
    """Extract normalized visible text from an XML node (collapse whitespace)."""
    if node is None:
        return ""
    return " ".join(" ".join(node.itertext()).split())


def _clean_tex_math(raw: str, *, display: bool) -> str:
    """Normalize a <tex-math> payload, stripping LaTeX document preambles and preserving delimiters."""
    if not raw:
        return ""
    match = _TEX_DOCUMENT_RE.search(raw)
    if match is not None:
        raw = match.group(1)
    text = " ".join(raw.split())
    if not text or text in ("$", "$$"):
        return ""

    if text.startswith("$$") and text.endswith("$$") and len(text) >= 4:
        return text if text[2:-2].strip() else ""
    if text.startswith("$") and text.endswith("$") and not text.startswith("$$") and len(text) >= 2:
        return text if text[1:-1].strip() else ""
    if (
        (text.startswith(r"\(") and text.endswith(r"\)"))
        or (text.startswith(r"\[") and text.endswith(r"\]"))
    ) and len(text) >= 4:
        return text if text[2:-2].strip() else ""
    if _TEX_ENV_RE.match(text):
        return text

    return f"$${text}$$" if display else f"${text}$"


def _extract_formula(el: etree._Element, *, display: bool, allow_fallback: bool) -> str:
    """Extract cleaned <tex-math> from <inline-formula> or <disp-formula> without MathML duplication."""
    tex_parts: list[str] = []
    label = ""

    def _collect_tex(node: etree._Element, is_root: bool) -> None:
        nonlocal label
        for child in node:
            tag = _localname(child.tag)
            if not tag:
                continue
            if tag == "tex-math":
                cleaned = _clean_tex_math("".join(child.itertext()), display=display)
                if cleaned:
                    tex_parts.append(cleaned)
            elif is_root and display and tag == "label" and not label:
                label = " ".join("".join(child.itertext()).split())
            elif tag in ("alternatives", "disp-formula", "inline-formula"):
                _collect_tex(child, False)

    _collect_tex(el, True)
    if tex_parts:
        formula = " ".join(tex_parts)
        if display and label and label not in formula:
            formula = f"{formula} {label}"
        return formula

    if not allow_fallback:
        return ""

    # Fallback for <inline-formula> (or in-paragraph <disp-formula>) without <tex-math>
    # (e.g. PMC OA articles that only carry MathML).
    fallback_parts: list[str] = []

    def _collect_fallback(node: etree._Element) -> None:
        if node.text:
            fallback_parts.append(node.text)
        for child in node:
            tag = _localname(child.tag)
            if tag in ("graphic", "inline-graphic", "label", "tex-math"):
                if child.tail:
                    fallback_parts.append(child.tail)
                continue
            if tag:
                _collect_fallback(child)
            if child.tail:
                fallback_parts.append(child.tail)

    _collect_fallback(el)
    return " ".join(" ".join(fallback_parts).split())


def _append_inline_token(parts: list[str], token: str) -> None:
    if parts and parts[-1] and not parts[-1][-1].isspace() and parts[-1][-1] not in "([{":
        parts.append(" ")
    parts.append(token)


def _extract_prose_text(
    node: etree._Element,
    *,
    nested_floats: list[etree._Element] | None = None,
    include_figures: bool = False,
    citations: list[tuple[int, int, str]] | None = None,
) -> str:
    """Extract normalized prose text from a JATS node, cleaning embedded math formulas."""
    if len(node) == 0:
        return " ".join((node.text or "").split())

    parts: list[str] = []
    anchors: list[tuple[int, int, str]] = []

    def _walk(el: etree._Element) -> None:
        if el.text:
            parts.append(el.text)
        for child in el:
            tag = _localname(child.tag)
            if not tag:
                if child.tail:
                    parts.append(child.tail)
                continue
            if tag == "inline-formula":
                math = _extract_formula(child, display=False, allow_fallback=True)
                if math:
                    _append_inline_token(parts, math)
                    if (
                        child.tail
                        and not child.tail[0].isspace()
                        and child.tail[0] not in _CLOSING_PUNCT
                    ):
                        parts.append(" ")
            elif tag == "disp-formula":
                math = _extract_formula(child, display=True, allow_fallback=True)
                if math:
                    parts.append(" ")
                    parts.append(math)
                    parts.append(" ")
            # Older indexes include inline group labels in the surrounding text.
            elif tag in _FLOAT_TAGS or (include_figures and tag == "fig-group"):
                if nested_floats is not None:
                    nested_floats.append(child)
            elif tag == "xref" and child.get("ref-type") == "bibr" and citations is not None:
                start = len(parts)
                _walk(child)
                anchors.extend((start, len(parts), rid) for rid in (child.get("rid") or "").split())
            elif tag == "break":
                parts.append(" ")
            elif tag in _BLOCK_TAGS:
                parts.append(" ")
                _walk(child)
                parts.append(" ")
            elif tag not in ("caption", "ref-list"):
                _walk(child)
            if child.tail:
                parts.append(child.tail)

    _walk(node)
    if anchors and citations is not None:
        # Map part boundaries to the exact text produced by whitespace normalization.
        starts = []
        ends = [0]
        length = 0
        space = False
        for part in parts:
            starts.append(length + int(length > 0 and (space or bool(part[:1].isspace()))))
            for char in part:
                if char.isspace():
                    space = True
                else:
                    length += 1 + int(space and length > 0)
                    space = False
            ends.append(length)
        citations.extend(
            (starts[a], ends[b], rid) for a, b, rid in anchors if a < b and starts[a] < ends[b]
        )
    return " ".join("".join(parts).split())


def _truncate_text(text: str, max_chars: int) -> str:
    """Truncate text cleanly to at most max_chars, preferring line or word boundaries."""
    if len(text) <= max_chars:
        return text
    if max_chars <= 3:
        return text[:max_chars]

    # Prefer keeping whole lines (table rows) when truncating multiline text.
    nl = text.rfind("\n", 0, max_chars - 3)
    if nl > 0:
        return text[:nl].rstrip() + "\n..."

    sp = text.rfind(" ", 0, max_chars - 2)
    if sp > max_chars // 2:
        return text[:sp].rstrip() + "..."
    return text[: max_chars - 3].rstrip() + "..."


class _CitedText(str):
    """Rendered text with position-preserving bibliographic cross-references."""

    citations: list[tuple[int, int, str]]

    def __new__(cls, text: str, citations: list[tuple[int, int, str]]) -> _CitedText:
        result = super().__new__(cls, text)
        result.citations = citations
        return result


def _cited_text(node: etree._Element, *, cell: bool = False) -> str:
    markers: list[tuple[int, int, str]] = []
    text = _extract_prose_text(node, citations=markers)
    if cell and "|" in text:
        markers = [
            (a + text.count("|", 0, a), b + text.count("|", 0, b), rid) for a, b, rid in markers
        ]
        text = text.replace("|", r"\|")
    return _CitedText(text, markers) if markers else text


def _join_cited(parts: list[str], sep: str) -> str:
    text = sep.join(parts)
    markers: list[tuple[int, int, str]] = []
    offset = 0
    for part in parts:
        if isinstance(part, _CitedText):
            markers.extend((a + offset, b + offset, rid) for a, b, rid in part.citations)
        offset += len(part) + len(sep)
    return _CitedText(text, markers) if markers else text


def _limit_cited(text: str, limit: int) -> str:
    result = _truncate_text(text, limit)
    if isinstance(text, _CitedText) and result != text:
        # Truncation replaces the omitted suffix with an ellipsis.
        kept = len(result.removesuffix("...").rstrip())
        return _CitedText(result, [(a, b, rid) for a, b, rid in text.citations if b <= kept])
    return result


def _caption_text(label: str, caption: str) -> str:
    if not label or not caption:
        return caption or label
    sep = " " if label[-1] in ".:;" else ": "
    return _join_cited([label, caption], sep)


def _linearize_table_wrap(
    tw: etree._Element,
    *,
    max_chars: int = DEFAULT_MAX_TABLE_CHARS,
    chunk_chars: int = CHUNK_TARGET_CHARS,
) -> list[str]:
    """Linearize a JATS <table-wrap> (+ optional label/caption/footnote) into bounded text.

    Returns one paragraph string for normal tables, or multiple header-repeating
    row-group strings for tables larger than `chunk_chars`, while strictly bounding
    total emitted characters across all returned segments to `<= max_chars`.
    """
    if max_chars <= 0:
        return []

    label = ""
    caption = ""
    table_el: etree._Element | None = None
    preformat_els: list[etree._Element] = []
    para_els: list[etree._Element] = []
    foot_els: list[etree._Element] = []

    for child in tw:
        tag = _localname(child.tag)
        if not tag:
            continue
        if tag == "label" and not label:
            label = _cited_text(child)
        elif tag == "caption" and not caption:
            caption = _cited_text(child)
        elif tag == "table" and table_el is None:
            table_el = child
        elif tag == "alternatives":
            for alt in child:
                alt_tag = _localname(alt.tag)
                if alt_tag == "table" and table_el is None:
                    table_el = alt
                elif alt_tag in ("preformat", "textual-form"):
                    preformat_els.append(alt)
        elif tag in ("preformat", "textual-form"):
            preformat_els.append(child)
        elif tag == "p":
            para_els.append(child)
        elif tag == "table-wrap-foot":
            foot_els.append(child)

    title_line = _caption_text(label, caption)

    header_rows: list[str] = []
    body_rows: list[str] = []
    sep_line = ""
    truncated = False
    # Allow a small buffer over max_chars during row extraction so we detect
    # truncation accurately without walking 10,000-row supplementary tables.
    scan_limit = max_chars + 256
    scanned = len(title_line)

    if table_el is not None:
        max_cols = 0

        def _extract_tr(tr: etree._Element, in_thead: bool) -> None:
            nonlocal max_cols, scanned, truncated
            if truncated:
                return
            cells: list[str] = []
            all_th = True
            row_chars = 2
            for cell in tr:
                ctag = _localname(cell.tag)
                if ctag not in ("th", "td"):
                    continue
                if ctag != "th":
                    all_th = False
                cell_text = _cited_text(cell, cell=True)
                cells.append(cell_text)
                row_chars += len(cell_text) + 3
                colspan_raw = (cell.get("colspan") or "").strip()
                if colspan_raw.isdigit():
                    span = min(int(colspan_raw), _MAX_COLSPAN)
                    if span > 1:
                        cells.extend("" for _ in range(span - 1))
                        row_chars += 3 * (span - 1)
                if scanned + row_chars > scan_limit:
                    truncated = True
                    break
            if not cells or not any(cells):
                return
            row_line = _join_cited(["| ", _join_cited(cells, " | "), " |"], "")
            max_cols = max(max_cols, len(cells))
            scanned += len(row_line) + 1
            if in_thead or (all_th and not body_rows):
                header_rows.append(row_line)
            else:
                body_rows.append(row_line)
            if scanned > scan_limit:
                truncated = True

        for section in table_el:
            if truncated:
                break
            stag = _localname(section.tag)
            if stag == "tr":
                _extract_tr(section, in_thead=False)
            elif stag in ("thead", "tbody", "tfoot"):
                in_thead = stag == "thead"
                for tr in section:
                    if truncated:
                        break
                    if _localname(tr.tag) == "tr":
                        _extract_tr(tr, in_thead=in_thead)

        if header_rows and max_cols > 0:
            sep_line = "| " + " | ".join("---" for _ in range(max_cols)) + " |"

    elif preformat_els:
        for pre in preformat_els:
            if truncated:
                break
            for raw_line in "".join(pre.itertext()).splitlines():
                line = " ".join(raw_line.split())
                if not line:
                    continue
                body_rows.append(line)
                scanned += len(line) + 1
                if scanned > scan_limit:
                    truncated = True
                    break

    elif para_els:
        for p in para_els:
            if truncated:
                break
            line = _cited_text(p)
            if not line:
                continue
            body_rows.append(line)
            scanned += len(line) + 1
            if scanned > scan_limit:
                truncated = True
                break

    foot_lines: list[str] = []
    if not truncated:
        for foot in foot_els:
            foot_text = _cited_text(foot)
            if foot_text:
                foot_lines.append(foot_text)
                scanned += len(foot_text) + 1
                if scanned > scan_limit:
                    truncated = True
                    break

    # Skip empty/image-only table-wraps that have neither table content nor a caption.
    if not header_rows and not body_rows and not foot_lines and not caption:
        return []

    prefix_lines = [line for line in (title_line, *header_rows, sep_line) if line]
    data_lines = body_rows + foot_lines
    all_lines = prefix_lines + data_lines
    full_text = _join_cited(all_lines, "\n")

    if not truncated and len(full_text) <= min(max_chars, chunk_chars):
        return [full_text]

    if max_chars <= chunk_chars or not data_lines:
        if len(full_text) > max_chars:
            return [_limit_cited(full_text, max_chars)]
        if truncated:
            return [_limit_cited(_join_cited([full_text, "..."], "\n"), max_chars)]
        return [full_text]

    # Split larger tables on row boundaries so each segment fits comfortably in the
    # chunk embedder window while repeating table caption/header for context.
    prefix_text = "\n".join(prefix_lines)
    repeat_prefix = bool(prefix_text) and len(prefix_text) + 1 < chunk_chars // 2

    segments: list[str] = []
    total_chars = 0
    hit_limit = truncated

    def _start_lines(first: bool) -> list[str]:
        if first:
            return list(prefix_lines)
        return list(prefix_lines) if repeat_prefix else []

    cur_lines = _start_lines(first=True)
    cur_len = sum(len(line) for line in cur_lines) + max(0, len(cur_lines) - 1)
    # Handle oversized prefix itself gracefully.
    if cur_len > max_chars:
        return [_limit_cited(_join_cited(cur_lines, "\n"), max_chars)]

    has_data_in_cur = False
    for line in data_lines:
        add_len = len(line) + (1 if cur_lines else 0)
        if has_data_in_cur and cur_len + add_len > chunk_chars:
            seg = _join_cited(cur_lines, "\n")
            if total_chars + len(seg) > max_chars:
                rem = max_chars - total_chars
                if rem > 0:
                    trunc = _limit_cited(seg, rem)
                    segments.append(trunc)
                    total_chars += len(trunc)
                hit_limit = True
                cur_lines = []
                break
            segments.append(seg)
            total_chars += len(seg)
            cur_lines = _start_lines(first=False)
            cur_len = sum(len(x) for x in cur_lines) + max(0, len(cur_lines) - 1)
            has_data_in_cur = False
            add_len = len(line) + (1 if cur_lines else 0)

        if total_chars + cur_len + add_len > max_chars:
            if not segments and not has_data_in_cur:
                cur_lines.append(line)
                seg = _limit_cited(_join_cited(cur_lines, "\n"), max_chars)
                segments.append(seg)
                total_chars += len(seg)
                cur_lines = []
            hit_limit = True
            break

        cur_lines.append(line)
        cur_len += add_len
        has_data_in_cur = True

    if cur_lines and (has_data_in_cur or not segments):
        seg = _join_cited(cur_lines, "\n")
        rem = max_chars - total_chars
        if rem > 0:
            if len(seg) > rem:
                seg = _limit_cited(seg, rem)
                hit_limit = True
            segments.append(seg)
            total_chars += len(seg)

    if hit_limit and segments:
        last = segments[-1]
        if not last.endswith("..."):
            rem = max_chars - (total_chars - len(last))
            if len(last) + 4 <= rem:
                segments[-1] = _join_cited([last, "..."], "\n")
            else:
                segments[-1] = _limit_cited(_join_cited([last, "..."], "\n"), rem)

    return [s for s in segments if s]


def _source_path_from_nodes(publisher_ids: list[etree._Element], member_name: str) -> str | None:
    # Earlier text-fetch archives used an unmarked publisher-id and named each
    # member after the input (e.g. guides/manual.pdf.xml). Journal publisher
    # IDs otherwise have no relationship to filenames.
    for node in publisher_ids:
        if node.get("specific-use") == "corpus-source":
            path = node.text or ""
            break
    else:
        path = member_name.removesuffix(".xml")
        if (
            member_name == path
            or not path.lower().endswith((".md", ".markdown", ".txt", ".pdf"))
            or not any(
                node.get("specific-use") is None and node.text == path for node in publisher_ids
            )
        ):
            return None
    # Import paths use POSIX separators on every platform.
    relative = PureWindowsPath(path)
    if path and not relative.anchor and ".." not in relative.parts:
        return path
    return None


def _page_number_from_sec(section: etree._Element) -> int | None:
    for child in section:
        if _localname(child.tag) == "label":
            label = (child.text or "").strip()
            if _PAGE_LABEL_RE.fullmatch(label):
                return int(label)
            break
    return None


def _parse_year_text(raw: str) -> int | None:
    if not raw:
        return None
    m = _YEAR_RE.search(raw)
    return int(m.group(1)) if m else None


def _pub_date_priority(node: etree._Element) -> int:
    pub_type = (
        (node.get("pub-type") or node.get("date-type") or node.get("publication-format") or "")
        .strip()
        .lower()
    )
    if pub_type in ("ppub", "pub", "print"):
        return 0
    if pub_type in ("epub", "electronic", "epub-ppub"):
        return 1
    if pub_type == "collection":
        return 2
    if pub_type == "pmc-release":
        return 4
    return 3


def _extract_contrib_author(contrib: etree._Element) -> str:
    ctype = (contrib.get("contrib-type") or "").strip().lower()
    if ctype and ctype != "author":
        return ""
    for child in contrib:
        tag = _localname(child.tag)
        if tag in ("name", "string-name"):
            surname = ""
            given = ""
            for part in child:
                ptag = _localname(part.tag)
                if ptag == "surname" and not surname:
                    surname = _txt(part)
                elif ptag == "given-names" and not given:
                    given = _txt(part)
            if surname and given:
                return f"{surname}, {given}"
            if surname or given:
                return surname or given
            if tag == "string-name":
                text = _txt(child)
                if text:
                    return text
        elif tag == "collab":
            text = _txt(child)
            if text:
                return text
    return ""


def _extract_section_title(sec: etree._Element) -> str | None:
    for child in sec:
        if _localname(child.tag) == "title":
            title = _extract_prose_text(child).strip()
            if title:
                return title
            break
    sec_type = (sec.get("sec-type") or "").strip()
    if sec_type and sec_type.lower() != "page":
        cleaned = " ".join(sec_type.replace("-", " ").replace("_", " ").split())
        if cleaned:
            return cleaned.title()
    return None


def _extract_table_section_label(tw: etree._Element) -> str:
    for child in tw:
        if _localname(child.tag) == "label":
            label = _extract_prose_text(child).strip().rstrip(".:;").strip()
            if label:
                return label
            break
    return "Table"


def _identifier(kind: str, value: str) -> str:
    value = value.strip()
    if kind == "pmcid":
        number = value.upper().removeprefix("PMC")
        return "PMC" + number if number.isascii() and number.isdecimal() else value
    if kind == "doi":
        return re.sub(r"^(?:https?://(?:dx\.)?doi\.org/|doi:\s*)", "", value, flags=re.I)
    return value


def _read_references(node: etree._Element) -> list[dict[str, str]] | None:
    """Read the article bibliography in order, including free-text JATS citations."""
    refs: list[dict[str, str]] | None = None
    for ref_list in node.iter("{*}ref-list"):
        if refs is None:
            refs = []
        for ref in ref_list:
            if _localname(ref.tag) != "ref":
                continue
            item: dict[str, str] = {"id": ref.get("id") or "", "citation": _txt(ref)}
            for field in ref.iterdescendants():
                tag = _localname(field.tag)
                key = {"label": "label", "article-title": "title", "year": "year"}.get(tag)
                value = ""
                if tag == "pub-id":
                    typ = (field.get("pub-id-type") or "").lower()
                    key = {"doi": "doi", "pmid": "pmid", "pmcid": "pmcid", "pmc": "pmcid"}.get(typ)
                elif tag == "ext-link":
                    href = field.get("{http://www.w3.org/1999/xlink}href") or _txt(field)
                    if re.match(r"https?://(?:dx\.)?doi\.org/10\.", href, re.I):
                        key, value = "doi", href
                elif tag == "source":
                    parent = field.getparent()
                    if parent is not None and parent.get("publication-type") in {
                        "book",
                        "report",
                        "thesis",
                    }:
                        key = "title"
                if key and (value := value or _txt(field)):
                    item.setdefault(key, _identifier(key, value))
            refs.append(item)
    return refs


def parse_jats(
    tree: etree._ElementTree,
    member_name: str = "",
    *,
    include_tables: bool = False,
    max_table_chars: int = DEFAULT_MAX_TABLE_CHARS,
    include_figures: bool = False,
    max_figure_chars: int = DEFAULT_MAX_FIGURE_CHARS,
) -> ArticleMeta:
    """Parse JATS (N)XML article in a single lxml pass into metadata and body chunks.

    Extracts <tex-math> from <inline-formula> and <disp-formula> (attaching small
    display equations to surrounding prose on the same page and section), optionally
    includes bounded tables and figure captions, populates optional
    paper metadata (`doi`, `year`, `authors`, `journal`) and chunk `section` labels,
    attributes PDF content to enclosing <sec sec-type="page"> physical page numbers,
    and excludes <ref-list>.
    """
    root = tree.getroot()
    if root is None:
        return {"pmid": "", "pmcid": "", "title": "", "abstract": "", "paragraphs": []}

    pmid = ""
    pmcid = ""
    doi = ""
    year: int | None = None
    best_year_prio = 99
    authors_list: list[str] = []
    journal_title = ""
    journal_abbrev = ""
    title_from_group = ""
    title_fallback = ""
    abstract = ""
    publisher_ids: list[etree._Element] = []

    references: list[dict[str, str]] | None = None
    paragraph_citations: dict[int, list[tuple[int, int, str]]] = {}
    abstract_citations: list[tuple[int, int, str]] = []
    paras: list[str] = []
    figure_paragraphs: list[int] = []
    pages: list[int | None] = []
    sections: list[str | None] = []
    prev_is_prose = False
    prev_page: int | None = None
    prev_section: str | None = None
    pending_formula = ""
    pending_formula_page: int | None = None
    pending_formula_section: str | None = None

    def _add_references(node: etree._Element) -> None:
        nonlocal references
        found = _read_references(node)
        if found is not None:
            if references is None:
                references = []
            references.extend(found)

    def _flush_pending_formula() -> None:
        nonlocal pending_formula, pending_formula_page, pending_formula_section
        nonlocal prev_is_prose, prev_page, prev_section
        if not pending_formula:
            return
        paras.append(pending_formula)
        pages.append(pending_formula_page)
        sections.append(pending_formula_section)
        prev_is_prose = False
        prev_page = pending_formula_page
        prev_section = pending_formula_section
        pending_formula = ""
        pending_formula_page = None
        pending_formula_section = None

    def _emit_item(text: str, page: int | None, section: str | None, *, is_prose: bool) -> None:
        nonlocal prev_is_prose, prev_page, prev_section
        paras.append(text)
        pages.append(page)
        sections.append(section)
        prev_is_prose = is_prose
        prev_page = page
        prev_section = section

    def _emit_table_wrap(tw: etree._Element, page: int | None) -> None:
        _flush_pending_formula()
        table_section = _extract_table_section_label(tw)
        for seg in _linearize_table_wrap(tw, max_chars=max_table_chars):
            if isinstance(seg, _CitedText):
                paragraph_citations[len(paras)] = seg.citations
            _emit_item(str(seg), page, table_section, is_prose=False)

    def _emit_figure(fig: etree._Element, page: int | None) -> None:
        # Keep embedded prose and tables in supplements, but skip their figures.
        if any(
            _localname(parent.tag) == "supplementary-material" for parent in fig.iterancestors()
        ):
            return
        caption_node = fig.find("{*}caption")
        if caption_node is None or max_figure_chars <= 0:
            return
        caption = _cited_text(caption_node)
        if not caption:
            return
        label_node = fig.find("{*}label")
        label = _cited_text(label_node) if label_node is not None else ""
        text = _limit_cited(_caption_text(label, caption), max_figure_chars)
        _flush_pending_formula()
        figure_paragraphs.append(len(paras))
        if isinstance(text, _CitedText) and text.citations:
            paragraph_citations[len(paras)] = text.citations
        section = label.rstrip(".:;").strip() or "Figure"
        _emit_item(str(text), page, section, is_prose=False)

    def _emit_float(node: etree._Element, page: int | None) -> None:
        tag = _localname(node.tag)
        if include_figures and tag in ("fig", "fig-group"):
            _emit_figure(node, page)
        elif include_tables and tag == "table-wrap":
            _emit_table_wrap(node, page)
        # A shared group caption can coexist with individually captioned panels.
        if tag in ("fig-group", "table-wrap-group", "floats-group"):
            for child in node:
                _emit_float(child, page)

    def _walk_front(
        node: etree._Element,
        *,
        in_direct_article_meta: bool,
        in_article_meta: bool,
        in_journal_meta: bool,
        in_title_group: bool,
    ) -> None:
        nonlocal pmid, pmcid, doi, year, best_year_prio
        nonlocal journal_title, journal_abbrev, title_from_group, title_fallback, abstract
        for child in node:
            tag = _localname(child.tag)
            if not tag:
                continue
            if tag == "article-id":
                pub_type = (child.get("pub-id-type") or "").lower()
                if pub_type == "pmid" and not pmid:
                    pmid = "".join(child.itertext()).strip()
                elif pub_type in {"pmc", "pmcid"} and not pmcid:
                    pmcid = _identifier("pmcid", "".join(child.itertext()))
                elif pub_type == "doi" and not doi:
                    doi = _identifier("doi", "".join(child.itertext()))
                if in_direct_article_meta and child.get("pub-id-type") == "publisher-id":
                    publisher_ids.append(child)
            elif tag == "article-title":
                raw_title = "".join(child.itertext()).strip()
                if in_title_group and not title_from_group:
                    title_from_group = raw_title
                if not title_fallback:
                    title_fallback = raw_title
            elif tag == "abstract":
                if not abstract:
                    abstract = _extract_prose_text(child, citations=abstract_citations)
            elif tag == "pub-date" and in_article_meta:
                prio = _pub_date_priority(child)
                if prio < best_year_prio:
                    cand_year: int | None = None
                    for sub in child:
                        stag = _localname(sub.tag)
                        if stag == "year":
                            cand_year = _parse_year_text("".join(sub.itertext()))
                            if cand_year is not None:
                                break
                    if cand_year is None:
                        cand_year = _parse_year_text("".join(child.itertext()))
                    if cand_year is not None:
                        year = cand_year
                        best_year_prio = prio
            elif tag == "contrib" and in_article_meta:
                author = _extract_contrib_author(child)
                if author:
                    authors_list.append(author)
            elif tag == "journal-title" and in_journal_meta:
                if not journal_title:
                    journal_title = _txt(child)
            elif tag == "abbrev-journal-title" and in_journal_meta:
                if not journal_abbrev:
                    journal_abbrev = _txt(child)
            elif tag == "ref-list":
                continue
            else:
                next_direct_meta = (
                    tag == "article-meta"
                    and _localname(node.tag) == "front"
                    and node.getparent() is root
                )
                _walk_front(
                    child,
                    in_direct_article_meta=next_direct_meta,
                    in_article_meta=in_article_meta or tag == "article-meta",
                    in_journal_meta=in_journal_meta or tag == "journal-meta",
                    in_title_group=(tag == "title-group"),
                )

    def _walk_body(
        node: etree._Element,
        current_page: int | None,
        current_section: str | None,
    ) -> None:
        nonlocal pending_formula, pending_formula_page, pending_formula_section
        nonlocal prev_is_prose, prev_page, prev_section
        for child in node:
            tag = _localname(child.tag)
            if not tag:
                continue
            if tag == "ref-list":
                _add_references(child)
                continue
            if tag == "caption":
                continue
            if tag == "sec":
                if child.get("sec-type") == "page":
                    _flush_pending_formula()
                    sec_page = _page_number_from_sec(child)
                    _walk_body(child, sec_page, current_section)
                    _flush_pending_formula()
                else:
                    sec_title = _extract_section_title(child)
                    if sec_title:
                        if (
                            current_section
                            and sec_title.lower() != current_section.lower()
                            and not current_section.lower().endswith(f"> {sec_title.lower()}")
                        ):
                            next_section = f"{current_section} > {sec_title}"
                        else:
                            next_section = sec_title
                    else:
                        next_section = current_section
                    if next_section != current_section:
                        _flush_pending_formula()
                    _walk_body(child, current_page, next_section)
                    if next_section != current_section:
                        _flush_pending_formula()
            elif tag == "p":
                nested_floats: list[etree._Element] = []
                markers: list[tuple[int, int, str]] = []
                text = _extract_prose_text(
                    child,
                    nested_floats=nested_floats if include_tables or include_figures else None,
                    include_figures=include_figures,
                    citations=markers,
                )
                if text:
                    if pending_formula:
                        if (
                            pending_formula_page == current_page
                            and pending_formula_section == current_section
                        ):
                            prefix = len(pending_formula) + 1
                            markers = [(a + prefix, b + prefix, rid) for a, b, rid in markers]
                            text = f"{pending_formula} {text}"
                            pending_formula = ""
                            pending_formula_page = None
                            pending_formula_section = None
                        else:
                            _flush_pending_formula()
                    if markers:
                        paragraph_citations[len(paras)] = markers
                    _emit_item(text, current_page, current_section, is_prose=True)
                for nested in nested_floats:
                    _emit_float(nested, current_page)
            elif tag == "disp-formula":
                eq = _extract_formula(child, display=True, allow_fallback=False)
                if not eq:
                    continue
                if len(eq) <= SMALL_FORMULA_MAX_CHARS:
                    if (
                        not pending_formula
                        and paras
                        and prev_is_prose
                        and prev_page == current_page
                        and prev_section == current_section
                        and len(paras[-1]) + 1 + len(eq)
                        <= CHUNK_TARGET_CHARS + SMALL_FORMULA_MAX_CHARS
                    ):
                        paras[-1] = f"{paras[-1]} {eq}"
                    elif (
                        pending_formula
                        and pending_formula_page == current_page
                        and pending_formula_section == current_section
                        and len(pending_formula) + 1 + len(eq) <= SMALL_FORMULA_MAX_CHARS
                    ):
                        pending_formula = f"{pending_formula} {eq}"
                    else:
                        _flush_pending_formula()
                        pending_formula = eq
                        pending_formula_page = current_page
                        pending_formula_section = current_section
                else:
                    _flush_pending_formula()
                    _emit_item(eq, current_page, current_section, is_prose=False)
            elif tag in ("fig", "table-wrap") or (include_figures and tag == "fig-group"):
                _emit_float(child, current_page)
            else:
                _walk_body(child, current_page, current_section)

    def _walk_root(node: etree._Element) -> None:
        nonlocal pmid, pmcid, doi, title_from_group, title_fallback, abstract, references
        for child in node:
            tag = _localname(child.tag)
            if tag in ("back", "ref-list"):
                _add_references(child)
                continue
            if not tag:
                continue
            if tag == "front":
                _walk_front(
                    child,
                    in_direct_article_meta=False,
                    in_article_meta=False,
                    in_journal_meta=False,
                    in_title_group=False,
                )
            elif tag == "body":
                _walk_body(child, None, None)
                _flush_pending_formula()
            elif tag == "floats-group":
                _emit_float(child, None)
            elif tag == "article-id":
                pub_type = (child.get("pub-id-type") or "").lower()
                if pub_type == "pmid" and not pmid:
                    pmid = "".join(child.itertext()).strip()
                elif pub_type in {"pmc", "pmcid"} and not pmcid:
                    pmcid = _identifier("pmcid", "".join(child.itertext()))
                elif pub_type == "doi" and not doi:
                    doi = _identifier("doi", "".join(child.itertext()))
            elif tag == "article-title":
                raw_title = "".join(child.itertext()).strip()
                if not title_fallback:
                    title_fallback = raw_title
            elif tag == "title-group":
                _walk_front(
                    child,
                    in_direct_article_meta=False,
                    in_article_meta=False,
                    in_journal_meta=False,
                    in_title_group=True,
                )
            elif tag == "abstract":
                if not abstract:
                    abstract = _extract_prose_text(child, citations=abstract_citations)
            else:
                _walk_root(child)

    _walk_root(root)

    title = title_from_group or title_fallback
    source = _source_path_from_nodes(publisher_ids, member_name)
    pdf = bool(source and source.lower().endswith(".pdf"))
    journal = journal_title or journal_abbrev
    authors = "; ".join(authors_list)

    meta: ArticleMeta = {
        "pmid": pmid,
        "pmcid": pmcid,
        "title": title or "",
        "abstract": abstract or "",
        "paragraphs": paras,
        "text_source": "jats-full-text" if paras else "jats",
    }
    from litkit.portable.record import jats_license

    license_name, license_url = jats_license(root.find("{*}front/{*}article-meta"))
    if license_name:
        meta["license"] = license_name
    if license_url:
        meta["license_url"] = license_url
    from litkit.ingest.publication_types import classify

    raw_type = root.get("article-type", "")
    subjects = root.findall("{*}front/{*}article-meta/{*}article-categories//{*}subject")
    related = root.findall("{*}front/{*}article-meta/{*}related-article")
    labels = [raw_type, *(_txt(node) for node in subjects)]
    if any(
        node.get("related-article-type") in {"retraction-in", "retraction-forward"}
        for node in related
    ):
        labels.append("retracted")
    meta["article_type"] = raw_type
    meta["publication_types"], meta["retracted"] = classify(labels)
    if references is not None:
        meta["references"] = references
    if figure_paragraphs:
        meta["figure_paragraphs"] = figure_paragraphs
    if paragraph_citations:
        meta["paragraph_citations"] = paragraph_citations
    if abstract_citations:
        meta["abstract_citations"] = abstract_citations
    if source:
        meta["source_path"] = source
    if pdf:
        meta["paragraph_pages"] = pages
    if any(s is not None for s in sections):
        meta["paragraph_sections"] = sections
    if doi:
        meta["doi"] = doi
    if year is not None:
        meta["year"] = year
    if authors:
        meta["authors"] = authors
    if journal:
        meta["journal"] = journal
    return meta


def parse_pubmed(tree: etree._ElementTree) -> ArticleMeta:
    """Parse PubMed XML (non-JATS) into a consistent structure."""
    # A PubmedArticleSet can contain multiple independent citations. This API
    # returns one record, so every field must be relative to the same record.
    records = tree.xpath('(//*[local-name()="PubmedArticle"])[1]')
    article = records[0] if records else tree.getroot()
    xp = article.xpath
    if _localname(article.tag) == "PubmedBookArticle" or (
        _localname(article.tag) == "PubmedArticleSet" and not records
    ):
        books = article.xpath("descendant-or-self::*[local-name()='PubmedBookArticle']")
        if books:
            xp = books[0].xpath
            title = xp(
                "string(.//*[local-name()='BookDocument']/*[local-name()='Book']/*[local-name()='BookTitle'])"
            )
            title = (
                xp("string(.//*[local-name()='BookDocument']/*[local-name()='ArticleTitle'])")
                or title
            )
            abstract = " ".join(
                _txt(n)
                for n in xp(
                    ".//*[local-name()='BookDocument']/*[local-name()='Abstract']/*[local-name()='AbstractText']"
                )
            )
            return {
                "pmid": xp(
                    "string(.//*[local-name()='BookDocument']/*[local-name()='PMID'])"
                ).strip(),
                "pmcid": "",
                "title": title.strip(),
                "abstract": abstract.strip(),
                "paragraphs": [],
                "text_source": "pubmed",
            }
    pmid = xp('string(.//*[local-name()="MedlineCitation"]/*[local-name()="PMID"][1])').strip()
    title = xp('string(.//*[local-name()="Article"]/*[local-name()="ArticleTitle"][1])').strip()
    abs_nodes = xp(
        './/*[local-name()="Article"]/*[local-name()="Abstract"]/*[local-name()="AbstractText"]'
    )
    if not abs_nodes:
        abs_nodes = xp(
            './/*[local-name()="MedlineCitation"]/*[local-name()="OtherAbstract"]/*[local-name()="AbstractText"]'
        )
    abstract = " ".join(_txt(n) for n in abs_nodes).strip()
    # The article's own IDs only: PubmedData/ReferenceList/Reference/ArticleIdList
    # holds the DOIs of cited papers.
    doi = (
        xp(
            'string(.//*[local-name()="PubmedData"]/*[local-name()="ArticleIdList"]'
            '/*[local-name()="ArticleId"][@IdType="doi"][1])'
        ).strip()
        or xp(
            'string(.//*[local-name()="Article"]/*[local-name()="ELocationID"][@EIdType="doi"][1])'
        ).strip()
    )
    year_raw = (
        xp(
            'string(.//*[local-name()="JournalIssue"]/*[local-name()="PubDate"]/*[local-name()="Year"][1])'
        ).strip()
        or xp(
            'string(.//*[local-name()="JournalIssue"]/*[local-name()="PubDate"]/*[local-name()="MedlineDate"][1])'
        ).strip()
    )
    year = _parse_year_text(year_raw)
    journal = (
        xp(
            'string(.//*[local-name()="Article"]/*[local-name()="Journal"]/*[local-name()="Title"][1])'
        ).strip()
        or xp(
            'string(.//*[local-name()="Article"]/*[local-name()="Journal"]/*[local-name()="ISOAbbreviation"][1])'
        ).strip()
        or xp(
            'string(.//*[local-name()="MedlineJournalInfo"]/*[local-name()="MedlineTA"][1])'
        ).strip()
    )
    authors_list: list[str] = []
    for author_el in xp(
        './/*[local-name()="Article"]/*[local-name()="AuthorList"]/*[local-name()="Author"]'
    ):
        last = ""
        fore = ""
        initials = ""
        collective = ""
        for sub in author_el:
            stag = _localname(sub.tag)
            if stag == "LastName" and not last:
                last = _txt(sub)
            elif stag == "ForeName" and not fore:
                fore = _txt(sub)
            elif stag == "Initials" and not initials:
                initials = _txt(sub)
            elif stag == "CollectiveName" and not collective:
                collective = _txt(sub)
        if last and (fore or initials):
            authors_list.append(f"{last}, {fore or initials}")
        elif last:
            authors_list.append(last)
        elif collective:
            authors_list.append(collective)

    meta: ArticleMeta = {
        "pmid": pmid,
        "pmcid": xp(
            'string(.//*[local-name()="PubmedData"]/*[local-name()="ArticleIdList"]/*[local-name()="ArticleId"][@IdType="pmc"][1])'
        ).strip(),
        "text_source": "pubmed",
        "title": title or "",
        "abstract": abstract or "",
        "paragraphs": [],
    }
    if doi:
        meta["doi"] = doi
    if year is not None:
        meta["year"] = year
    from litkit.ingest.publication_types import classify

    types = xp(
        './/*[local-name()="MedlineCitation"]/*[local-name()="Article"]'
        '/*[local-name()="PublicationTypeList"]/*[local-name()="PublicationType"]'
    )
    labels = [_txt(node) for node in types]
    if xp('.//*[local-name()="CommentsCorrections"][@RefType="RetractionIn"]'):
        labels.append("retracted")
    meta["publication_types"], meta["retracted"] = classify(labels)
    if authors_list:
        meta["authors"] = "; ".join(authors_list)
    if journal:
        meta["journal"] = journal
    return meta


def parse_xml_fileobj(
    fobj: IO[bytes],
    member_name: str = "",
    *,
    include_tables: bool = False,
    max_table_chars: int = DEFAULT_MAX_TABLE_CHARS,
    include_figures: bool = False,
    max_figure_chars: int = DEFAULT_MAX_FIGURE_CHARS,
) -> ArticleMeta | None:
    """Parse a single XML/JATS/PubMed record from an open binary file-like object.

    This uses a defensive lxml parser (recovery enabled; entity resolution, DTD
    loading, and network access disabled) to tolerate imperfect inputs and avoid
    external resource fetches. Large documents are allowed via `huge_tree=True`.

    Parameters
    ----------
    fobj : IO[bytes]
        Readable binary file-like object positioned at the start of an XML
        document. The caller retains ownership and is responsible for closing it.
    member_name : str
        Archive member name (used for legacy corpus-source detection).
    include_tables : bool
        When True, linearize JATS <table-wrap> elements into indexable text.
    max_table_chars : int
        Maximum total characters emitted per <table-wrap> when enabled.
    include_figures : bool
        Emit JATS figure captions as standalone passages.
    max_figure_chars : int
        Maximum characters per figure, including its label.

    Returns:
    -------
    Optional[ArticleMeta]
        Parsed metadata on success; `None` if parsing fails or if the document
        does not contain recognizable JATS/PubMed content.

    Notes:
    -----
    - Parse errors are swallowed and result in `None` rather than raising.
    - The returned structure is produced by `_parse_tree(...)`.
    """
    try:
        parser = etree.XMLParser(
            recover=True,
            huge_tree=True,
            resolve_entities=False,
            load_dtd=False,
            no_network=True,
            dtd_validation=False,
        )
        tree = etree.parse(fobj, parser=parser)
    except Exception:
        return None
    return _parse_tree(
        tree,
        member_name,
        include_tables=include_tables,
        max_table_chars=max_table_chars,
        include_figures=include_figures,
        max_figure_chars=max_figure_chars,
    )


def _parse_tree(
    tree: etree._ElementTree,
    member_name: str,
    *,
    include_tables: bool = False,
    max_table_chars: int = DEFAULT_MAX_TABLE_CHARS,
    include_figures: bool = False,
    max_figure_chars: int = DEFAULT_MAX_FIGURE_CHARS,
) -> ArticleMeta | None:
    root = tree.getroot()
    if root is None:
        return None
    rootname = _localname(root.tag).lower()
    if rootname == "article":
        meta = parse_jats(
            tree,
            member_name,
            include_tables=include_tables,
            max_table_chars=max_table_chars,
            include_figures=include_figures,
            max_figure_chars=max_figure_chars,
        )
    else:
        meta = parse_pubmed(tree)
        # Fallback: sometimes PubMed-ish roots still contain JATS sections
        if not (meta["title"] or meta["abstract"]):
            meta = parse_jats(
                tree,
                member_name,
                include_tables=include_tables,
                max_table_chars=max_table_chars,
                include_figures=include_figures,
                max_figure_chars=max_figure_chars,
            )
    if not (meta["title"] or meta["abstract"] or meta["paragraphs"]):
        return None
    return meta


# -------------------------------
# Chunking helper
# -------------------------------
def pack_paragraphs(
    paras: list[str],
    max_chars: int = CHUNK_TARGET_CHARS,
    min_chars: int = BODY_MIN_CHARS,
    overlap_chars: int = CHUNK_OVERLAP_CHARS,
) -> list[str]:
    """Greedy pack paragraphs, then add a small character overlap between
    consecutive chunks to reduce claim-splitting.

    The overlap is a character window from the previous chunk’s tail: for each
    chunk i > 0, we prefix it with the last `overlap_chars` characters of chunk i-1.
    """
    chunks: list[str] = []
    buf: list[str] = []
    total = 0

    def _flush_buf():
        nonlocal chunks, buf, total
        if not buf:
            return
        cur = " ".join(buf)
        if len(cur) < min_chars and chunks:
            chunks[-1] = chunks[-1] + " " + cur
        else:
            chunks.append(cur)
        buf, total = [], 0

    for p in paras:
        if buf and total + len(p) + 1 > max_chars:
            _flush_buf()
        buf.append(p)
        total += len(p) + 1
    _flush_buf()

    if overlap_chars > 0 and len(chunks) > 1:
        out = [chunks[0]]
        for i in range(1, len(chunks)):
            tail = chunks[i - 1][-overlap_chars:]
            out.append((tail + " " + chunks[i]).strip())
        chunks = out
    return chunks


# -------------------------------
# TAR helpers
# -------------------------------
def _is_tar_path(p: Path) -> bool:
    s = p.name.lower()
    return s.endswith(_TAR_EXTS)


def iter_tar_paths(
    tar_dir: str | Path | None,
    manifest: str | Path | None = None,
) -> Iterator[Path]:
    """Yield paths to tar-like archives, optionally driven by a manifest.

    If `manifest` is provided, it is read line-by-line to select which shards to yield.
    Each non-empty, non-comment line may be:
      - an absolute or relative path to a tar file, or
      - a basename (optionally without an extension). If no extension is given,
        each known tar extension in `_TAR_EXTS` is tried in order.

    When resolving relative entries from a manifest, the base directory is:
      * `Path(tar_dir)` if `tar_dir` is given, else
      * the directory containing the manifest file.

    Lines starting with '#' and blank lines are ignored. Duplicate resolved paths
    are de-duplicated while preserving their first occurrence order.

    Without a manifest, the function lists *only the top level* of `tar_dir`
    (non-recursive) and yields files whose names end with any extension in
    `_TAR_EXTS`, in lexicographic order.

    In a manifest file, inline comments after # are allowed.

    Parameters
    ----------
    tar_dir : str | Path | None
        Base directory used to resolve relative manifest entries and, when no
        manifest is given, the directory to scan for tar files. May be None when
        a manifest is provided. In that case, the manifest's parent is used.
    manifest : str | Path | None
        Optional path to a text file specifying shards (one per line).

    Yields:
    ------
    Path
        Resolved filesystem paths to existing files whose names end with a known
        tar extension. Unresolvable tokens (missing files / wrong suffix) are skipped.

    Notes:
    -----
    This function does not open or validate the files as tar archives; it only
    checks for existence and filename suffix via `_is_tar_path`.
    """

    def _resolve_token(tok: str, base: Path) -> Path | None:
        candidate = base / tok
        extensions = ("",) if _is_tar_path(candidate) else _TAR_EXTS
        error_detail = ""
        for ext in extensions:
            archive = Path(f"{candidate}{ext}")
            try:
                if archive.is_file():
                    return archive.resolve()
            except OSError as e:
                # Another suffix may be readable or short enough for this filesystem.
                error_detail = f": {e}"
        logger.warning(
            "[manifest] skipping unresolved entry %r (base=%s)%s", tok, base, error_detail
        )
        return None

    if manifest is not None:
        mf = Path(manifest)
        base = Path(tar_dir) if tar_dir is not None else mf.parent
        seen: set[Path] = set()
        for line in mf.read_text(encoding="utf-8").splitlines():
            raw = line.split("#", 1)[0].strip()  # allow inline comments
            if not raw:
                continue
            p = _resolve_token(raw, base)
            if p is not None and p not in seen:
                seen.add(p)
                yield p
        return

    # No manifest: require a directory to scan.
    if tar_dir is None:
        raise ValueError("Either --tar-dir or --tar-manifest must be provided.")

    root = Path(tar_dir)
    for p in sorted(root.iterdir()):  # not recursive, by design
        if p.is_file() and _is_tar_path(p):
            yield p


def _iter_xml_members(tf: tarfile.TarFile, exts: Iterable[str]) -> Iterator[tarfile.TarInfo]:
    suffixes = tuple(ext.lower() for ext in exts)
    while True:
        try:
            member = tf.next()
        except (tarfile.TarError, OSError, EOFError) as e:
            logger.warning("[tar] error iterating %s: %s", tf.name, e)
            return
        if member is None:
            return
        # Python 3.12 caches every header even with next(). We only extract
        # regular files by TarInfo, so later members need no name lookup.
        tf.members.clear()
        if member.isfile() and member.name.lower().endswith(suffixes):
            yield member


def iter_tar_xml_member_names(
    tar_path: str | Path,
    exts: Iterable[str] = _XML_EXTS,
) -> Iterator[str]:
    """Iterate member names inside a tar that look like XML, streaming safely."""
    if str(tar_path).lower().endswith(".xml.gz"):
        for record, _ in iter_tar_xml_streams(tar_path, exts):
            yield record.name
        return
    with _open_tar_safely(tar_path) as tf:
        if tf is not None:
            for member in _iter_xml_members(tf, exts):
                yield member.name


def count_tar_xml_members(tar_path: str | Path, exts: Iterable[str] = _XML_EXTS) -> int:
    """Count XML/NXML members in a tar/tgz."""
    return sum(1 for _ in iter_tar_xml_member_names(tar_path, exts))


def iter_tar_xml_streams(
    tar_path: str | Path,
    exts: Iterable[str] = _XML_EXTS,
    *,
    legacy_member: Callable[[str, IO[bytes]], bool] | None = None,
) -> Iterator[tuple[tarfile.TarInfo, IO[bytes]]]:
    from litkit.ingest.pubmed_bulk import member_records

    if str(tar_path).lower().endswith(".xml.gz"):
        path = Path(tar_path)
        stat = path.stat()
        source = SimpleNamespace(name=path.name[:-3], size=stat.st_size, mtime=stat.st_mtime)
        with gzip.open(path, "rb") as stream:
            yield from member_records(source, stream, distribution=True)
        return
    with _open_tar_safely(tar_path) as tf:
        if tf is None:
            return

        def open_legacy(info, source):
            return (
                tf.extractfile(info) if legacy_member and legacy_member(info.name, source) else None
            )

        for member in _iter_xml_members(tf, exts):
            try:
                stream = tf.extractfile(member)
            except (tarfile.TarError, OSError, EOFError) as e:
                logger.warning("[tar] cannot extract %s from %s: %s", member.name, tar_path, e)
                continue
            if stream is not None:
                with stream:
                    yield from member_records(
                        member, stream, open_legacy=open_legacy if legacy_member else None
                    )


# -------------------------------
# Parallel XML parsing
# -------------------------------
# Thread-local storage for tracking which threads actually did work
_xml_thread_stats: dict[int, int] = {}
_xml_thread_stats_lock = threading.Lock()


def get_xml_thread_stats() -> dict[int, int]:
    """Get XML parsing thread utilization stats (thread_id -> file_count)."""
    with _xml_thread_stats_lock:
        return dict(_xml_thread_stats)


def reset_xml_thread_stats() -> None:
    """Reset XML parsing thread utilization stats."""
    global _xml_thread_stats
    with _xml_thread_stats_lock:
        _xml_thread_stats = {}


def _parse_xml_bytes(
    data: bytes,
    member_name: str = "",
    *,
    include_tables: bool = False,
    max_table_chars: int = DEFAULT_MAX_TABLE_CHARS,
    include_figures: bool = False,
    max_figure_chars: int = DEFAULT_MAX_FIGURE_CHARS,
) -> tuple[ArticleMeta | None, int]:
    """Parse XML from bytes. Thread-safe worker function.

    Returns (result, thread_id) for utilization tracking.
    """
    tid = threading.get_ident()

    try:
        parser = etree.XMLParser(
            recover=True,
            huge_tree=True,
            resolve_entities=False,
            load_dtd=False,
            no_network=True,
            dtd_validation=False,
        )
        tree = etree.parse(io.BytesIO(data), parser=parser)
        result = _parse_tree(
            tree,
            member_name,
            include_tables=include_tables,
            max_table_chars=max_table_chars,
            include_figures=include_figures,
            max_figure_chars=max_figure_chars,
        )
    except Exception:
        result = None

    # Track thread utilization (silent - summary printed at end)
    with _xml_thread_stats_lock:
        _xml_thread_stats[tid] = _xml_thread_stats.get(tid, 0) + 1

    return result, tid


class TarMemberMeta:
    """Minimal file metadata from a tar member, used for checkpointing."""

    __slots__ = ("name", "size", "mtime", "content_sha256", "bulk_record")

    def __init__(
        self,
        name: str,
        size: int,
        mtime: float,
        content_sha256: bytes | None = None,
        bulk_record: bool = False,
    ):
        self.name = name
        self.size = size
        self.mtime = mtime
        self.content_sha256 = content_sha256
        self.bulk_record = bulk_record


def parallel_iter_tar_articles(
    tar_path: str | Path,
    workers: int = 8,
    exts: Iterable[str] = _XML_EXTS,
    yield_in_order: bool = True,
    *,
    include_tables: bool = False,
    max_table_chars: int = DEFAULT_MAX_TABLE_CHARS,
    include_figures: bool = False,
    max_figure_chars: int = DEFAULT_MAX_FIGURE_CHARS,
) -> Iterator[tuple[TarMemberMeta, ArticleMeta]]:
    """Iterate over articles in a tar file, parsing XML in parallel.

    This function reads tar members sequentially (tar format requires this),
    but parses the XML content in parallel using a thread pool.

    Parameters
    ----------
    tar_path : str | Path
        Path to tar file (compressed or uncompressed).
    workers : int
        Number of parallel parsing threads (default: 8).
    exts : Iterable[str]
        File extensions to consider as XML (default: .nxml, .xml).
    yield_in_order : bool
        If True (default), results are yielded in tar file order to support
        count-based checkpoint resume. If False, yields in completion order
        (faster but incompatible with checkpoint resume by count).
    include_tables : bool
        When True, linearize JATS <table-wrap> elements into indexable text.
    max_table_chars : int
        Maximum total characters emitted per <table-wrap> when enabled.
    include_figures : bool
        Emit JATS figure captions as standalone passages.
    max_figure_chars : int
        Maximum characters per figure, including its label.

    Yields
    ------
    tuple[TarMemberMeta, ArticleMeta]
        (member_meta, parsed_article) for each successfully parsed XML file.
        member_meta contains name, size, mtime for checkpointing.

    Notes
    -----
    - Uncompressed .tar files allow faster I/O since no decompression is needed.
    - XML parsing (lxml) releases the GIL during C operations, so threading
      provides real parallelism.
    - Memory usage is bounded: O(workers * 4) results buffered at most.
    """
    max_pending = workers * 4
    with (
        closing(iter_tar_xml_streams(tar_path, exts)) as streams,
        ThreadPoolExecutor(max_workers=workers) as pool,
    ):
        pending = {}  # Insertion order is tar order, including unsuccessful parses.
        while True:
            while len(pending) < max_pending:
                item = next(streams, None)
                if item is None:
                    break
                member, stream = item
                try:
                    data = stream.read()
                except (tarfile.TarError, OSError, EOFError) as e:
                    logger.warning("[tar] cannot read %s from %s: %s", member.name, tar_path, e)
                    continue
                if include_tables or include_figures:
                    future = pool.submit(
                        _parse_xml_bytes,
                        data,
                        member.name,
                        include_tables=include_tables,
                        max_table_chars=max_table_chars,
                        include_figures=include_figures,
                        max_figure_chars=max_figure_chars,
                    )
                else:
                    future = pool.submit(_parse_xml_bytes, data, member.name)
                pending[future] = TarMemberMeta(
                    member.name,
                    member.size,
                    member.mtime,
                    hashlib.sha256(data).digest(),
                    getattr(member, "bulk_record", False),
                )

            if not pending:
                return
            if yield_in_order:
                # Waiting on the oldest also bounds completed results behind a slow member.
                ready = (next(iter(pending)),)
            else:
                ready, _ = wait(pending, return_when=FIRST_COMPLETED)
            for future in ready:
                meta = pending.pop(future)
                try:
                    article, _ = future.result()
                except Exception as e:
                    logger.warning("[parse] error parsing %s: %s", meta.name, e)
                    continue
                if article is not None:
                    yield meta, article


# Public API
__all__ = [
    "ArticleMeta",
    "TarMemberMeta",
    # constants
    "CHUNK_TARGET_CHARS",
    "BODY_MIN_CHARS",
    "CHUNK_OVERLAP_CHARS",
    "DEFAULT_MAX_FIGURE_CHARS",
    "DEFAULT_MAX_TABLE_CHARS",
    "SMALL_FORMULA_MAX_CHARS",
    # parsers + helpers
    "parse_jats",
    "parse_pubmed",
    "parse_xml_fileobj",
    "pack_paragraphs",
    # tar helpers
    "iter_tar_paths",
    "iter_tar_xml_member_names",
    "count_tar_xml_members",
    "iter_tar_xml_streams",
    "parallel_iter_tar_articles",
    # utilization stats
    "get_xml_thread_stats",
    "reset_xml_thread_stats",
]
