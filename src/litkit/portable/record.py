"""Build inputs needed to reproduce an article's passages and embeddings."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

from litkit import __version__

SOURCE_SCHEMA = """CREATE TABLE IF NOT EXISTS build_sources(
    path TEXT NOT NULL, sha256 TEXT NOT NULL, size INTEGER NOT NULL,
    settings TEXT NOT NULL, PRIMARY KEY(path, sha256, settings))"""


def file_hash(path):
    with Path(path).open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def model_record(embedder):
    if embedder is None:
        return None
    return {
        "name": getattr(embedder, "model_id", None),
        "revision": getattr(embedder, "revision", None),
    }


def settings_record(target, minimum, overlap, tables, table_limit, paper, chunk):
    return dict(
        litkit_version=__version__,
        chunk_target_chars=target,
        chunk_min_chars=minimum,
        chunk_overlap=overlap,
        include_tables=tables,
        max_table_chars=table_limit,
        paper_model=model_record(paper),
        chunk_model=model_record(chunk),
    )


def source_record(path, settings):
    path = Path(path)
    before = path.stat()
    digest = file_hash(path)
    after = path.stat()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise ValueError(f"Source changed while recording its checksum: {path}")
    return str(path), digest, after.st_size, json.dumps(settings, sort_keys=True)


def jats_license(meta):
    """Return an article's license label and URL from its own permissions."""
    if meta is None:
        return None, None
    for node in meta.findall("{*}permissions/{*}license"):
        href = node.get("{http://www.w3.org/1999/xlink}href") or node.get("href")
        if not href:
            link = node.find(".//{*}ext-link")
            if link is not None:
                href = link.get("{http://www.w3.org/1999/xlink}href")
        if href and (
            cc := re.match(
                r"https?://(?:www\.)?creativecommons\.org/(licenses|publicdomain)/([\w-]+)/(\d+\.\d+)(?:/|$)",
                href,
                re.I,
            )
        ):
            if cc[1].lower() == "licenses":
                return "CC-" + cc[2].upper() + "-" + cc[3], href
            if cc[2].lower() == "zero":
                return "CC0-" + cc[3], href
        label = node.get("license-type") or " ".join(" ".join(node.itertext()).split())
        if label or href:
            return label or "other", href
    return None, None
