# src/litkit/build/helpers.py
"""Helper functions for the build pipeline.

Functions:
- pack_paragraphs: Greedy text chunking with overlap
- dedupe_papers_with_doc_ids: Deduplicate paper buffers
- dedupe_chunks_with_doc_ids: Deduplicate chunk buffers
- ensure_parent: Create parent directory if needed
- maybe_fsync_dir: Optional directory fsync for NFS safety
"""

from __future__ import annotations

import os
from bisect import bisect_left
from itertools import groupby
from pathlib import Path

from litkit.ingest.ingest import ArticleMeta

# Default chunking parameters (can be overridden via args)
CHUNK_TARGET_CHARS = 1200
BODY_MIN_CHARS = 300
CHUNK_OVERLAP_CHARS = 200


def pack_paragraphs(
    paras: list[str],
    max_chars: int = CHUNK_TARGET_CHARS,
    min_chars: int = BODY_MIN_CHARS,
    overlap_chars: int = CHUNK_OVERLAP_CHARS,
) -> list[str]:
    """Greedy pack paragraphs, then add a small character overlap between
    consecutive chunks to reduce claim-splitting.

    Args:
        paras: List of paragraph strings to pack
        max_chars: Target maximum characters per chunk
        min_chars: Minimum characters per chunk (short chunks merge with previous)
        overlap_chars: Character overlap between consecutive chunks

    Returns:
        List of packed chunk strings
    """
    chunks: list[str] = []
    buf: list[str] = []
    total = 0

    def _flush_buf() -> None:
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


class PackedChunk(tuple):
    """A `(text, page)` 2-tuple that also carries an optional `section` attribute."""

    section: str | None
    citations: tuple[str, ...]

    def __new__(cls, text: str, page: int | None, section: str | None = None) -> PackedChunk:
        obj = super().__new__(cls, (text, page))
        obj.section = section
        obj.citations = ()
        return obj


def pack_body(
    meta: ArticleMeta, max_chars: int, min_chars: int, overlap_chars: int
) -> list[PackedChunk]:
    """Pack the body for indexing and training, keeping overlap within one page and section."""
    body_paras = meta["paragraphs"]
    if body_paras:
        paragraphs = body_paras
        pages = meta.get("paragraph_pages") or [None] * len(paragraphs)
        sections = meta.get("paragraph_sections") or [None] * len(paragraphs)
    elif meta["abstract"]:
        paragraphs = [meta["abstract"]]
        pages = [None]
        sections = ["Abstract"]
    else:
        return []

    markers = (
        meta.get("paragraph_citations", {})
        if body_paras
        else {0: meta.get("abstract_citations", [])}
    )
    chunks: list[PackedChunk] = []
    # Each figure stands alone, even if adjacent captions or prose share its label.
    figures = set(meta.get("figure_paragraphs", ()))
    for (page, section, _), group in groupby(
        enumerate(zip(pages, sections, paragraphs, strict=True)),
        key=lambda item: (item[1][0], item[1][1], item[0] if item[0] in figures else None),
    ):
        texts: list[str] = []
        anchors: list[tuple[int, int, str]] = []
        offset = 0
        for i, (_, _, paragraph) in group:
            anchors.extend((a + offset, b + offset, rid) for a, b, rid in markers.get(i, ()))
            texts.append(paragraph)
            offset += len(paragraph) + 1
        # Pack the unchanged passage text. A reference in the repeated tail
        # belongs to both chunks only when its complete marker is visible.
        anchors.sort()
        starts = [a for a, _, _ in anchors]
        offset = 0
        previous = ""
        for base in pack_paragraphs(texts, max_chars, min_chars, 0):
            tail = previous[-overlap_chars:] if overlap_chars > 0 else ""
            text = (tail + " " + base).strip() if tail else base
            chunk = PackedChunk(text, page, section)
            end = offset + len(base)
            left = end - len(text)
            within = anchors[bisect_left(starts, left) : bisect_left(starts, end)]
            chunk.citations = tuple(dict.fromkeys(rid for _, b, rid in within if b <= end))
            chunks.append(chunk)
            previous = base
            offset = end + 1
    return chunks


def paper_input(meta):
    title = (meta.get("title") or "").strip()
    abstract = (meta.get("abstract") or "").strip()
    return (title + " " + abstract).strip() or (
        meta["paragraphs"][0][:800] if meta["paragraphs"] else "untitled"
    )


def article_passages(meta, paper_text, target, minimum, overlap):
    """Yield the stable ordinal, text, page, section and citations for each vector."""
    abstract_refs = tuple(dict.fromkeys(rid for _, _, rid in meta.get("abstract_citations", [])))
    if paper_text:
        yield -1, paper_text, None, (
            "Abstract" if (meta.get("abstract") or "").strip() else None
        ), abstract_refs
    for ordinal, chunk in enumerate(pack_body(meta, target, minimum, overlap)):
        yield ordinal, chunk[0], chunk[1], getattr(chunk, "section", None), getattr(
            chunk, "citations", ()
        )


def dedupe_papers_with_doc_ids(
    ids: list[int], texts: list[str], doc_ids: list[str], *, keep_last: bool = False
) -> tuple[list[int], list[str], list[str]]:
    """Return aligned values in first-ID order, optionally retaining later revisions.

    Args:
        ids: Paper database IDs
        texts: Paper text (title + abstract)
        doc_ids: Content-addressed document IDs

    Returns:
        Tuple of (unique_ids, unique_texts, unique_doc_ids)
    """
    entries = {}
    for pid, text, doc_id in zip(ids, texts, doc_ids, strict=False):
        if keep_last or pid not in entries:
            entries[pid] = (text, doc_id)
    return list(entries), [v[0] for v in entries.values()], [v[1] for v in entries.values()]


def dedupe_chunks_with_doc_ids(
    ids: list[int], texts: list[str], paper_doc_ids: list[str], ords: list[int]
) -> tuple[list[int], list[str], list[str], list[int]]:
    """Keep the first occurrence of each id; return aligned id/text/paper_doc_id/ord lists.

    Args:
        ids: Chunk database IDs
        texts: Chunk text content
        paper_doc_ids: Parent paper document IDs
        ords: Chunk ordinals within papers

    Returns:
        Tuple of (unique_ids, unique_texts, unique_paper_doc_ids, unique_ords)
    """
    out_ids: list[int] = []
    out_texts: list[str] = []
    out_doc_ids: list[str] = []
    out_ords: list[int] = []
    seen: set[int] = set()
    for i, t, d, o in zip(ids, texts, paper_doc_ids, ords, strict=False):
        if i in seen:
            continue
        seen.add(i)
        out_ids.append(i)
        out_texts.append(t)
        out_doc_ids.append(d)
        out_ords.append(o)
    return out_ids, out_texts, out_doc_ids, out_ords


def ensure_parent(path: Path) -> None:
    """Ensure parent directory of `path` exists."""
    path.parent.mkdir(parents=True, exist_ok=True)


def maybe_fsync_dir(p: Path) -> None:
    """Optional: fsync the containing directory for extra safety on some NFS setups.

    Controlled by env var LITKIT_SEGMENT_FSYNC_DIR (default "1" = enabled).
    """
    if os.environ.get("LITKIT_SEGMENT_FSYNC_DIR", "1") != "1":
        return
    try:
        dfd = os.open(str(p.parent), os.O_RDONLY)
        try:
            os.fsync(dfd)
        finally:
            os.close(dfd)
    except Exception:
        pass
