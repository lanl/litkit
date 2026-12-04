# src/litkit/embeddings/factory.py

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .base import Embedder  # protocol for type hints
from .devices import detect_device, resolve_embed_devices
from .sbert_mpnet import SBERT_ID, ChunkEmbedderSBERT
from .specter2 import SPECTER2_ID, PaperEmbedderSpecter2


def _workspace_model(db_path, kind):
    """A restored index must continue to use its release's embedding space."""
    from litkit.config.paths import WorkspacePaths
    from litkit.db.handoff import readable_database
    from litkit.db.schema import get_workspace_meta

    path = db_path if db_path is not None else WorkspacePaths.from_env_or_default().db_path
    if not path.is_file():
        return {}
    with readable_database(path) as db:
        record = get_workspace_meta(db, "vector_release_models")
    if not record:
        return {}
    model = json.loads(record).get(kind)
    return {"model_id": model["name"], "revision": model["revision"]} if model else {}


def make_paper_embedder(*, db_path: Path | None = None) -> tuple[Embedder, dict[str, Any]]:
    """
    Instantiate the paper-level embedder (SPECTER2).

    Returns
    -------
    (embedder, cfg)
        embedder : object implementing Embedder.encode(list[str]) -> np.ndarray
        cfg      : dict with metadata (model id, dim, device info if available)
    """
    e = PaperEmbedderSpecter2(**_workspace_model(db_path, "papers"))
    dim = getattr(e, "dim", 768)
    cfg = {
        "type": "paper",
        "impl": "PaperEmbedderSpecter2",
        "model_id": getattr(e, "model_id", SPECTER2_ID),
        "dim": int(dim),
        "device": getattr(e, "device", detect_device()),
    }
    return e, cfg


def make_chunk_embedder(
    devices: str | list[str] | None = "auto",
    *,
    workers: int = 1,
    force_devices: bool = False,
    db_path: Path | None = None,
) -> tuple[Embedder, dict[str, Any]]:
    """
    Instantiate the chunk-level embedder (SBERT all-mpnet-base-v2).

    Parameters
    ----------
    devices : "auto" | list[str] | None
        Device spec (e.g., ["cuda:0","cuda:1"], ["cpu"], ["mps"]). "auto" picks sensibly.
    workers : int
        Cap on concurrent GPU workers when multi-GPU is used (pool spawns ≤ this).
    force_devices : bool
        If True, accept loose tokens without validation (e.g., "cuda:1").

    Returns
    -------
    (embedder, cfg)
        embedder : object implementing Embedder.encode(list[str]) -> np.ndarray
        cfg      : dict with metadata (model id, dim, devices, workers)
    """

    spec = ",".join(devices) if isinstance(devices, list) else (devices or "auto")
    dev_list = resolve_embed_devices(spec, force=force_devices)
    e = ChunkEmbedderSBERT(devices=dev_list, workers=workers, **_workspace_model(db_path, "chunks"))
    dim = getattr(e, "dim", 768)
    cfg = {
        "type": "chunk",
        "impl": "ChunkEmbedderSBERT",
        "model_id": getattr(e, "model_id", SBERT_ID),
        "dim": int(dim),
        "devices": list(dev_list),
        "workers": int(workers),
    }
    return e, cfg


__all__ = ["make_paper_embedder", "make_chunk_embedder"]
