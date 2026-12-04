"""Read and verify article inputs for local rebuilds and on-demand passage search."""

from __future__ import annotations

import io
import os
import tempfile
from pathlib import Path

from lxml import etree

from litkit.build.helpers import article_passages, paper_input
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
    return {key: settings[key] for key in ("include_tables", "max_table_chars")}


def license_allowed(meta, manifest):
    return not manifest["licenses"] or (meta.get("license") or "unknown") in manifest["licenses"]


def settings_for_article(mapping, paper_id, sources):
    rows = mapping.execute(
        """SELECT DISTINCT f.source FROM files f JOIN articles a ON a.id=f.paper_id
           WHERE a.id=? AND (a.current_file IS NULL OR a.current_file=f.original)""",
        (paper_id,),
    )
    options = [sources[name] for (name,) in rows]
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


def verified_article(mapping, pid, meta, settings):
    expected = dict(mapping.execute("SELECT ord,digest FROM passages WHERE paper_id=?", (pid,)))
    actual = {ordinal: digest(text) for ordinal, text, *_ in passages(meta, settings)}
    paper_hash = mapping.execute("SELECT digest FROM articles WHERE id=?", (pid,)).fetchone()[0]
    return paper_hash == digest(paper_input(meta)) and expected == actual
