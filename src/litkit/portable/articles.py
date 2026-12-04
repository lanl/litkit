"""Read and verify article inputs for local rebuilds and on-demand passage search."""

from __future__ import annotations

import io
import os
import re
import tempfile
from pathlib import Path

from litkit.build.helpers import article_passages, paper_input
from litkit.ingest.ingest import parse_xml_fileobj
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
    meta = parse_xml_fileobj(io.BytesIO(raw), **parser_options(settings))
    pmcid = metadata.get("pmcid")
    if not re.fullmatch(r"PMC[0-9]+", pmcid or ""):
        raise ValueError("No fetchable PMCID")
    if meta is None or meta.get("pmcid") != pmcid:
        raise ValueError(f"Fetched article identity differs from {pmcid}")
    return meta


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
