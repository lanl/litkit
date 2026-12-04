"""Content-checked passage citations. Hash the full stored text, including whitespace."""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3

_CHECKED = re.compile(
    r"evidence:v1:(.+)#chunk:(-?[0-9]+)~([0-9a-f]{24}(?:\.[0-9a-f]{24})?)", re.DOTALL
)


def text_digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:24]


def source_digest(doc_id: str | None, doi: str | None, path: str | None, title: str | None) -> str:
    identity = [(value or "").strip() for value in (doc_id, doi, path, title)]
    return text_digest(json.dumps(identity, ensure_ascii=False, separators=(",", ":")))


def evidence_handle(location: str, ordinal: int, text: str, source: str) -> str:
    """Bind a passage to its untruncated text and a numeric record to its source metadata."""
    base = location.rsplit("#", 1)[0]
    checksum = text_digest(text)
    if base.startswith("paper:"):
        checksum += "." + source
    return f"evidence:v1:{base}#chunk:{ordinal}~{checksum}"


class StaleHandleError(ValueError):
    def __init__(self, handle: str, replacement: str | None = None) -> None:
        self.handle = handle
        self.replacement = replacement
        message = f"The saved passage no longer matches {handle!r}."
        if replacement:
            message += f" Use {replacement}."
        super().__init__(message)


def parse_evidence_handle(value: str) -> tuple[str, int, str] | None:
    match = _CHECKED.fullmatch(value.strip())
    if match is None:
        return None
    base, ordinal, checksum = match.groups()
    if len(ordinal.lstrip("-")) > 19 or not -(2**63) <= int(ordinal) < 2**63:
        raise StaleHandleError(value)
    return base, int(ordinal), checksum


def check_passage(
    db: sqlite3.Connection,
    paper_id: int,
    handle: str,
    parsed: tuple[str, int, str],
) -> None:
    base, ordinal, saved = parsed
    checksum, _, source = saved.partition(".")
    if base.startswith("paper:"):
        cursor = db.execute("SELECT * FROM papers WHERE id=?", (paper_id,))
        row = cursor.fetchone()
        if row is None:
            raise StaleHandleError(handle)
        fields = dict(zip((col[0] for col in cursor.description), row, strict=True))
        if source != source_digest(
            fields.get("doc_id"), fields.get("doi"), fields.get("source_path"), fields.get("title")
        ):
            raise StaleHandleError(handle)
    elif source:
        raise StaleHandleError(handle)
    rows = db.execute(
        "SELECT text FROM chunks WHERE paper_id=? AND ord=?", (paper_id, ordinal)
    ).fetchmany(2)
    if len(rows) == 1 and text_digest(rows[0][0] or "") == checksum:
        return
    # Only a stale citation scans the remaining chunks of this one paper.
    matches = []
    for new_ord, text in db.execute(
        "SELECT ord, text FROM chunks WHERE paper_id=? AND ord<>? ORDER BY ord", (paper_id, ordinal)
    ):
        if text_digest(text or "") == checksum:
            matches.append(new_ord)
            if len(matches) == 2:
                break
    replacement = None
    if len(matches) == 1:
        (count,) = db.execute(
            "SELECT count(*) FROM chunks WHERE paper_id=? AND ord=?", (paper_id, matches[0])
        ).fetchone()
        if count == 1:
            replacement = f"evidence:v1:{base}#chunk:{matches[0]}~{saved}"
    raise StaleHandleError(handle, replacement)
