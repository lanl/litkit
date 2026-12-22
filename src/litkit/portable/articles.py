"""Read and verify article inputs for local rebuilds and on-demand passage search."""

from __future__ import annotations

import hashlib
import io
import os
import re
import tempfile
from pathlib import Path

from lxml import etree

from litkit.build.helpers import article_passages, paper_input
from litkit.concurrent.locking import FileLock
from litkit.ingest.ingest import _parse_tree
from litkit.ingest.publication_types import publication_fields, publication_source
from litkit.portable.release import digest


def passages(meta, settings):
    return article_passages(
        meta,
        paper_input(meta),
        settings["chunk_target_chars"],
        settings["chunk_min_chars"],
        settings["chunk_overlap"],
    )


def parser_options(settings):
    # Releases predating figure support use the parser's default (off).
    keys = ("include_tables", "max_table_chars", "include_figures", "max_figure_chars")
    return {key: settings[key] for key in keys if key in settings}


def license_allowed(meta, manifest):
    return not manifest["licenses"] or (meta.get("license") or "unknown") in manifest["licenses"]


def prepare_shared_editions(mapping):
    # Earlier releases only recorded the final owner of each member name.
    if not mapping.execute("SELECT 1 FROM sqlite_master WHERE name='shared_editions'").fetchone():
        mapping.execute(
            """CREATE TEMP VIEW IF NOT EXISTS shared_editions AS
               SELECT a.id AS paper_id,f.source,f.member FROM articles a JOIN files f
               ON f.original=a.current_file WHERE a.id<>f.paper_id"""
        )


def article_sources(mapping, paper_id):
    rows = mapping.execute(
        """SELECT f.source,f.member FROM files f JOIN articles a ON a.id=f.paper_id
           WHERE a.id=? AND (a.current_file IS NULL OR a.current_file=f.original) ORDER BY f.original""",
        (paper_id,),
    ).fetchall()
    return (
        rows
        or mapping.execute(
            "SELECT source,member FROM shared_editions WHERE paper_id=?", (paper_id,)
        ).fetchall()
    )


def settings_for_article(paper_id, locations, sources):
    options = [sources[name] for name, _ in locations]
    if not options or any(config != options[0] for config in options[1:]):
        raise ValueError(f"Cannot determine unique build settings for paper {paper_id}")
    return options[0]


def model_settings(manifest, kind):
    key = "paper_model" if kind == "papers" else "chunk_model"
    models = [s["settings"][key] for s in manifest["sources"]]
    if not models or any(m != models[0] for m in models[1:]):
        raise ValueError(f"Cannot search or extend {kind} with mixed or missing model revisions")
    return models[0]


def load_model(kind, mode, model):
    """Instantiate only the exact local snapshot needed for a query or changed inputs."""
    from litkit.embeddings.sbert_mpnet import ChunkEmbedderSBERT
    from litkit.embeddings.specter2 import PaperEmbedderSpecter2

    options = dict(model_id=model["name"], revision=model["revision"])
    if kind == "papers" and mode == "specter2":
        return PaperEmbedderSpecter2(device="cpu", **options)
    return ChunkEmbedderSBERT(devices=["cpu"], **options)


def cache_path(root, manifest, pid):
    return Path(root) / manifest["checksums"]["mapping.sqlite3"] / f"{pid}.xml"


def cache_sources(path, metadata):
    """Return each fetchable identifier and its XML cache, plus any older shared cache."""
    identifiers = [metadata.get(key) for key in ("pmcid", "pmid")]
    if metadata.get("text_source") == "pubmed" or (
        metadata.get("article_type") is None and metadata.get("publication_types")
    ):
        identifiers.reverse()
    identifiers = [i for i in identifiers if re.fullmatch(r"(?:PMC)?[0-9]+", i or "")]
    if len(identifiers) < 2:
        return [(identifiers[0] if identifiers else None, path)]
    # Older two-identifier downloads did not record which endpoint supplied them.
    return [(i, path.with_name(f"{path.stem}.{i}.xml")) for i in identifiers] + [(None, path)]


def parse_cached(raw, metadata, settings):
    parser = etree.XMLParser(
        resolve_entities=False, load_dtd=False, no_network=True, huge_tree=True
    )
    try:
        tree = etree.parse(io.BytesIO(raw), parser)
    except (ValueError, etree.XMLSyntaxError) as error:
        raise ValueError("Incomplete or invalid article XML") from error
    meta = _parse_tree(tree, "", **parser_options(settings))
    if meta is None:
        raise ValueError("Missing article record")
    identifiers = [(metadata.get(k), meta.get(k)) for k in ("pmcid", "pmid")]
    if not any(a and a == b for a, b in identifiers) or any(
        a and b and a != b for a, b in identifiers
    ):
        raise ValueError("Fetched article identifiers differ from the release")
    return meta


def status_fields(meta, content_sha, original_member, released):
    """Carry a sidecar's status only when the exact publisher member can be verified."""
    fingerprint = released.get("publication_source")
    if (
        original_member
        and fingerprint
        and publication_source(original_member, content_sha).hex() == fingerprint
    ):
        return {k: released.get(k) for k in ("article_type", "publication_types", "retracted")}
    raw_type, types, retracted = publication_fields(meta, None)
    return dict(article_type=raw_type, publication_types=types, retracted=retracted)


def write_cache(path, raw):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        temporary = Path(handle.name)
    try:
        temporary.write_bytes(raw)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def write_cached_article(path, raw):
    # Serialize both replacements. An interrupted write is detected by the
    # checksum before the next reader accepts the XML.
    with FileLock(path.parent / ".article-cache.lock"):
        write_cache(path.with_suffix(".sha256"), hashlib.sha256(raw).hexdigest().encode("ascii"))
        write_cache(path, raw)


def read_cached_article(path, mapping, pid, metadata, settings):
    raw = path.read_bytes()
    try:
        expected = path.with_suffix(".sha256").read_bytes()
    except FileNotFoundError:
        expected = None
    if expected is not None and hashlib.sha256(raw).hexdigest().encode("ascii") != expected:
        raise ValueError("Cached article checksum mismatch")
    meta = parse_cached(raw, metadata, settings)
    if expected is None and not verified_article(mapping, pid, meta, settings):
        raise ValueError("Unverified legacy cached article")
    return raw, meta


def verified_article(mapping, pid, meta, settings):
    expected = dict(mapping.execute("SELECT ord,digest FROM passages WHERE paper_id=?", (pid,)))
    actual = {ordinal: digest(text) for ordinal, text, *_ in passages(meta, settings)}
    paper_hash = mapping.execute("SELECT digest FROM articles WHERE id=?", (pid,)).fetchone()[0]
    return paper_hash == digest(paper_input(meta)) and expected == actual
