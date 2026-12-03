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

import io
import logging
import re
import tarfile
import threading
from collections.abc import Iterable, Iterator
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import closing, contextmanager
from pathlib import Path, PureWindowsPath
from typing import IO, Any, NotRequired, TypedDict

from lxml import etree

logger = logging.getLogger(__name__)

# Local defaults kept to avoid new coupling; callers usually pass explicit values.
CHUNK_TARGET_CHARS = 1200
BODY_MIN_CHARS = 300
CHUNK_OVERLAP_CHARS = 200
DEFAULT_MAX_TABLE_CHARS = 4000
SMALL_FORMULA_MAX_CHARS = 300

# Ingest XML and JATS/NXML files
_XML_EXTS = (".nxml", ".xml")
_TAR_EXTS = (".tar", ".tar.gz", ".tgz", ".tar.bz2", ".tbz2", ".tar.xz", ".txz")

_PAGE_LABEL_RE = re.compile(r"[1-9][0-9]{0,8}")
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
_SKIP_IN_PROSE_TAGS = frozenset({"ref-list", "fig", "caption", "table-wrap", "table-wrap-group"})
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
        excluding figures/tables/captions/refs.
    """

    pmid: str
    pmcid: str
    title: str
    abstract: str
    paragraphs: list[str]
    source_path: NotRequired[str]
    paragraph_pages: NotRequired[list[int | None]]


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
    nested_tables: list[etree._Element] | None = None,
) -> str:
    """Extract normalized prose text from a JATS node, cleaning embedded math formulas."""
    if len(node) == 0:
        return " ".join((node.text or "").split())

    parts: list[str] = []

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
            elif tag in _SKIP_IN_PROSE_TAGS:
                if nested_tables is not None:
                    if tag == "table-wrap":
                        nested_tables.append(child)
                    elif tag == "table-wrap-group":
                        for sub in child:
                            if _localname(sub.tag) == "table-wrap":
                                nested_tables.append(sub)
            elif tag == "break":
                parts.append(" ")
            elif tag in _BLOCK_TAGS:
                parts.append(" ")
                _walk(child)
                parts.append(" ")
            else:
                _walk(child)
            if child.tail:
                parts.append(child.tail)

    _walk(node)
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
            label = _extract_prose_text(child)
        elif tag == "caption" and not caption:
            caption = _extract_prose_text(child)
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

    if label and caption:
        sep = " " if label[-1] in ".:;" else ": "
        title_line = f"{label}{sep}{caption}"
    else:
        title_line = caption or label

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
                cell_text = _extract_prose_text(cell).replace("|", r"\|")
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
            row_line = "| " + " | ".join(cells) + " |"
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
            line = _extract_prose_text(p)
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
            foot_text = _extract_prose_text(foot)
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
    full_text = "\n".join(all_lines)

    if not truncated and len(full_text) <= min(max_chars, chunk_chars):
        return [full_text]

    if max_chars <= chunk_chars or not data_lines:
        if len(full_text) > max_chars:
            return [_truncate_text(full_text, max_chars)]
        if truncated:
            return [_truncate_text(full_text + "\n...", max_chars)]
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
        return [_truncate_text("\n".join(cur_lines), max_chars)]

    has_data_in_cur = False
    for line in data_lines:
        add_len = len(line) + (1 if cur_lines else 0)
        if has_data_in_cur and cur_len + add_len > chunk_chars:
            seg = "\n".join(cur_lines)
            if total_chars + len(seg) > max_chars:
                rem = max_chars - total_chars
                if rem > 0:
                    trunc = _truncate_text(seg, rem)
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
                seg = _truncate_text("\n".join(cur_lines), max_chars)
                segments.append(seg)
                total_chars += len(seg)
                cur_lines = []
            hit_limit = True
            break

        cur_lines.append(line)
        cur_len += add_len
        has_data_in_cur = True

    if cur_lines and (has_data_in_cur or not segments):
        seg = "\n".join(cur_lines)
        rem = max_chars - total_chars
        if rem > 0:
            if len(seg) > rem:
                seg = _truncate_text(seg, rem)
                hit_limit = True
            segments.append(seg)
            total_chars += len(seg)

    if hit_limit and segments:
        last = segments[-1]
        if not last.endswith("..."):
            rem = max_chars - (total_chars - len(last))
            if len(last) + 4 <= rem:
                segments[-1] = last + "\n..."
            else:
                segments[-1] = _truncate_text(last + "\n...", rem)

    return [s for s in segments if s]


def _source_path_from_nodes(
    publisher_ids: list[etree._Element], member_name: str
) -> str | None:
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


def parse_jats(
    tree: etree._ElementTree,
    member_name: str = "",
    *,
    include_tables: bool = False,
    max_table_chars: int = DEFAULT_MAX_TABLE_CHARS,
) -> ArticleMeta:
    """Parse JATS (N)XML article in a single lxml pass into metadata and body chunks.

    Extracts <tex-math> from <inline-formula> and <disp-formula> (attaching small
    display equations to surrounding prose on the same page), optionally linearizes
    <table-wrap> elements bounded by `max_table_chars`, attributes PDF content to
    enclosing <sec sec-type="page"> physical page numbers, and excludes <ref-list>.
    """
    root = tree.getroot()
    if root is None:
        return {"pmid": "", "pmcid": "", "title": "", "abstract": "", "paragraphs": []}

    pmid = ""
    pmcid = ""
    title_from_group = ""
    title_fallback = ""
    abstract = ""
    publisher_ids: list[etree._Element] = []

    paras: list[str] = []
    pages: list[int | None] = []
    prev_is_prose = False
    prev_page: int | None = None
    pending_formula = ""
    pending_formula_page: int | None = None

    def _flush_pending_formula() -> None:
        nonlocal pending_formula, pending_formula_page, prev_is_prose, prev_page
        if not pending_formula:
            return
        paras.append(pending_formula)
        pages.append(pending_formula_page)
        prev_is_prose = False
        prev_page = pending_formula_page
        pending_formula = ""
        pending_formula_page = None

    def _emit_item(text: str, page: int | None, *, is_prose: bool) -> None:
        nonlocal prev_is_prose, prev_page
        paras.append(text)
        pages.append(page)
        prev_is_prose = is_prose
        prev_page = page

    def _emit_table_wrap(tw: etree._Element, page: int | None) -> None:
        if not include_tables:
            return
        _flush_pending_formula()
        for seg in _linearize_table_wrap(tw, max_chars=max_table_chars):
            _emit_item(seg, page, is_prose=False)

    def _walk_front(node: etree._Element, *, in_direct_article_meta: bool, in_title_group: bool) -> None:
        nonlocal pmid, pmcid, title_from_group, title_fallback, abstract
        for child in node:
            tag = _localname(child.tag)
            if not tag:
                continue
            if tag == "article-id":
                pub_type = (child.get("pub-id-type") or "").lower()
                if pub_type == "pmid" and not pmid:
                    pmid = "".join(child.itertext()).strip()
                elif pub_type == "pmcid" and not pmcid:
                    pmcid = "".join(child.itertext()).strip()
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
                    abstract = _extract_prose_text(child)
            elif tag == "ref-list":
                continue
            else:
                next_meta = in_direct_article_meta or (
                    tag == "article-meta" and _localname(node.tag) == "front" and node.getparent() is root
                )
                _walk_front(
                    child,
                    in_direct_article_meta=next_meta and tag == "article-meta",
                    in_title_group=(tag == "title-group"),
                )

    def _walk_body(node: etree._Element, current_page: int | None) -> None:
        nonlocal pending_formula, pending_formula_page, prev_is_prose, prev_page
        for child in node:
            tag = _localname(child.tag)
            if not tag:
                continue
            if tag in ("ref-list", "fig", "caption"):
                continue
            if tag == "sec":
                if child.get("sec-type") == "page":
                    _flush_pending_formula()
                    sec_page = _page_number_from_sec(child)
                    _walk_body(child, sec_page)
                    _flush_pending_formula()
                else:
                    _walk_body(child, current_page)
            elif tag == "p":
                nested_tables: list[etree._Element] = []
                text = _extract_prose_text(
                    child, nested_tables=nested_tables if include_tables else None
                )
                if text:
                    if pending_formula:
                        if pending_formula_page == current_page:
                            text = f"{pending_formula} {text}"
                            pending_formula = ""
                            pending_formula_page = None
                        else:
                            _flush_pending_formula()
                    _emit_item(text, current_page, is_prose=True)
                for tw in nested_tables:
                    _emit_table_wrap(tw, current_page)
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
                        and len(paras[-1]) + 1 + len(eq)
                        <= CHUNK_TARGET_CHARS + SMALL_FORMULA_MAX_CHARS
                    ):
                        paras[-1] = f"{paras[-1]} {eq}"
                    elif (
                        pending_formula
                        and pending_formula_page == current_page
                        and len(pending_formula) + 1 + len(eq) <= SMALL_FORMULA_MAX_CHARS
                    ):
                        pending_formula = f"{pending_formula} {eq}"
                    else:
                        _flush_pending_formula()
                        pending_formula = eq
                        pending_formula_page = current_page
                else:
                    _flush_pending_formula()
                    _emit_item(eq, current_page, is_prose=False)
            elif tag == "table-wrap":
                _emit_table_wrap(child, current_page)
            else:
                _walk_body(child, current_page)

    def _walk_floats(node: etree._Element) -> None:
        if not include_tables:
            return
        for child in node:
            tag = _localname(child.tag)
            if not tag:
                continue
            if tag == "table-wrap":
                _emit_table_wrap(child, None)
            elif tag == "table-wrap-group":
                _walk_floats(child)

    def _walk_root(node: etree._Element) -> None:
        nonlocal pmid, pmcid, title_from_group, title_fallback, abstract
        for child in node:
            tag = _localname(child.tag)
            if not tag or tag in ("back", "ref-list"):
                continue
            if tag == "front":
                _walk_front(child, in_direct_article_meta=False, in_title_group=False)
            elif tag == "body":
                _walk_body(child, None)
                _flush_pending_formula()
            elif tag == "floats-group":
                _walk_floats(child)
            elif tag == "article-id":
                pub_type = (child.get("pub-id-type") or "").lower()
                if pub_type == "pmid" and not pmid:
                    pmid = "".join(child.itertext()).strip()
                elif pub_type == "pmcid" and not pmcid:
                    pmcid = "".join(child.itertext()).strip()
            elif tag == "article-title":
                raw_title = "".join(child.itertext()).strip()
                if not title_fallback:
                    title_fallback = raw_title
            elif tag == "title-group":
                _walk_front(child, in_direct_article_meta=False, in_title_group=True)
            elif tag == "abstract":
                if not abstract:
                    abstract = _extract_prose_text(child)
            else:
                _walk_root(child)

    _walk_root(root)

    title = title_from_group or title_fallback
    source = _source_path_from_nodes(publisher_ids, member_name)
    pdf = bool(source and source.lower().endswith(".pdf"))

    meta: ArticleMeta = {
        "pmid": pmid,
        "pmcid": pmcid,
        "title": title or "",
        "abstract": abstract or "",
        "paragraphs": paras,
    }
    if source:
        meta["source_path"] = source
    if pdf:
        meta["paragraph_pages"] = pages
    return meta


def parse_pubmed(tree: etree._ElementTree) -> ArticleMeta:
    """Parse PubMed XML (non-JATS) into a consistent structure."""
    xp = tree.xpath
    pmid = xp('string(//*[local-name()="PubmedArticle"]//*[local-name()="PMID"][1])').strip() or ""
    title = xp('string(//*[local-name()="Article"]/*[local-name()="ArticleTitle"][1])').strip()
    abs_nodes = xp(
        '//*[local-name()="Article"]/*[local-name()="Abstract"]/*[local-name()="AbstractText"]'
    )
    abstract = " ".join([_txt(n) for n in abs_nodes]).strip()
    return {
        "pmid": pmid,
        "pmcid": "",
        "title": title or "",
        "abstract": abstract or "",
        "paragraphs": [],
    }


def parse_xml_fileobj(
    fobj: IO[bytes],
    member_name: str = "",
    *,
    include_tables: bool = False,
    max_table_chars: int = DEFAULT_MAX_TABLE_CHARS,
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
        Maximum total characters emitted per <table-wrap> when `include_tables` is True.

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
    )


def _parse_tree(
    tree: etree._ElementTree,
    member_name: str,
    *,
    include_tables: bool = False,
    max_table_chars: int = DEFAULT_MAX_TABLE_CHARS,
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
        logger.warning("[manifest] skipping unresolved entry %r (base=%s)%s", tok, base, error_detail)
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
) -> Iterator[tuple[tarfile.TarInfo, IO[bytes]]]:
    with _open_tar_safely(tar_path) as tf:
        if tf is None:
            return
        for member in _iter_xml_members(tf, exts):
            try:
                stream = tf.extractfile(member)
            except (tarfile.TarError, OSError, EOFError) as e:
                logger.warning("[tar] cannot extract %s from %s: %s", member.name, tar_path, e)
                continue
            if stream is not None:
                with stream:
                    yield member, stream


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
        )
    except Exception:
        result = None

    # Track thread utilization (silent - summary printed at end)
    with _xml_thread_stats_lock:
        _xml_thread_stats[tid] = _xml_thread_stats.get(tid, 0) + 1

    return result, tid


class TarMemberMeta:
    """Minimal file metadata from a tar member, used for checkpointing."""
    __slots__ = ("name", "size", "mtime")

    def __init__(self, name: str, size: int, mtime: float):
        self.name = name
        self.size = size
        self.mtime = mtime


def parallel_iter_tar_articles(
    tar_path: str | Path,
    workers: int = 8,
    exts: Iterable[str] = _XML_EXTS,
    yield_in_order: bool = True,
    *,
    include_tables: bool = False,
    max_table_chars: int = DEFAULT_MAX_TABLE_CHARS,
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
        Maximum total characters emitted per <table-wrap> when `include_tables` is True.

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
                if include_tables:
                    future = pool.submit(
                        _parse_xml_bytes,
                        data,
                        member.name,
                        include_tables=include_tables,
                        max_table_chars=max_table_chars,
                    )
                else:
                    future = pool.submit(_parse_xml_bytes, data, member.name)
                pending[future] = TarMemberMeta(member.name, member.size, member.mtime)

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
