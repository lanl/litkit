"""IVF-PQ training utilities for litkit.build.

This module provides functions for training IVF-PQ indices for chunk vectors.
"""

from __future__ import annotations

import json
import math
import os
import random
import time
from pathlib import Path
from typing import TYPE_CHECKING

import faiss
import numpy as np

from litkit.build.helpers import ensure_parent, maybe_fsync_dir, pack_body
from litkit.index import (
    PQ_BITS,
    auto_set_nprobe,
    faiss_save_force,
    flat_ip_index,
    ivfpq_index,
    safe_pq_m,
)
from litkit.ingest import iter_tar_paths
from litkit.ingest.ingest import (
    DEFAULT_MAX_FIGURE_CHARS,
    DEFAULT_MAX_TABLE_CHARS,
    count_tar_xml_members,
    iter_tar_xml_streams,
    parse_xml_fileobj,
)
from litkit.progress import Progress as _Progress
from litkit.progress import Pulse as _Pulse
from litkit.progress import eprint as _eprint
from litkit.progress import phase as _phase

if TYPE_CHECKING:
    from litkit.embeddings.base import Embedder


# Default training parameters (match cli.py constants)
TRAIN_CHUNK_SAMPLES = 150_000
BATCH_TRAIN_FLUSH = 4000


def _effective_nlist(
    n_train: int,
    requested_nlist: int,
    min_nlist: int = 16,
    *,
    user_forced: bool = False,
) -> int:
    """Calculate effective nlist for IVF training based on data size.

    Args:
        n_train: Number of training samples
        requested_nlist: Requested nlist value from user
        min_nlist: Minimum nlist floor
        user_forced: If True, user explicitly set --ivf-nlist

    Returns:
        Effective nlist value, capped by training data constraints
    """
    if n_train <= 0:
        return 0

    cap_by_data = min(requested_nlist, n_train)
    cap_by_heuristic = min(n_train, max(1, int(4 * math.sqrt(n_train))))
    dynamic_floor = 128 if (n_train >= 100_000 and not user_forced) else min_nlist
    floor = min(n_train, max(1, dynamic_floor))

    return max(floor, min(cap_by_data, cap_by_heuristic))


def _clear_trained_flag(flag_path: Path) -> None:
    """Remove the chunk trained flag file if it exists."""
    try:
        flag_path.unlink()
    except FileNotFoundError:
        pass
    except Exception as e:
        _eprint(f"[train] WARNING: could not remove {flag_path}: {e}")


def train_ivfpq_index(
    *,
    chunk_dim: int,
    chunk_embedder: Embedder,
    tar_dir: Path | None,
    tar_manifest: Path | None,
    # Index parameters
    ivf_nlist: int,
    pq_m: int,
    nprobe: int | None,
    ivf_nlist_forced: bool = False,
    # Chunking parameters
    chunk_target_chars: int = 1200,
    chunk_min_chars: int = 300,
    chunk_overlap: int = 200,
    include_tables: bool = False,
    max_table_chars: int = DEFAULT_MAX_TABLE_CHARS,
    include_figures: bool = False,
    max_figure_chars: int = DEFAULT_MAX_FIGURE_CHARS,
    chunk_embed_bs: int = 64,
    # Training budget
    train_samples: int = TRAIN_CHUNK_SAMPLES,
    batch_train_flush: int = BATCH_TRAIN_FLUSH,
    # Paths
    chunk_index_path: Path,
    chunk_trained_flag: Path,
    faiss_lock_path: Path,
    db_lock_path: Path,
    FileLock: type,
    # Control
    is_faiss_writer: bool = True,
) -> faiss.Index:
    """Train IVF-PQ chunk index or fall back to FLAT.

    Collects training samples by streaming chunks from tar files,
    embeds them, and trains an IVF-PQ index. Falls back to FLAT
    if insufficient training data or training fails.

    Args:
        chunk_dim: Embedding dimension for chunks
        chunk_embedder: Embedder instance for chunk encoding
        tar_dir: Directory containing tar shards
        tar_manifest: Manifest file with tar paths (overrides tar_dir)
        ivf_nlist: Requested IVF nlist parameter
        pq_m: PQ m parameter (subquantizers)
        nprobe: IVF probe count (None = auto)
        ivf_nlist_forced: True if user explicitly set --ivf-nlist
        chunk_target_chars: Target chars per chunk
        chunk_min_chars: Minimum chars per chunk
        chunk_overlap: Overlap chars between chunks
        chunk_embed_bs: Batch size for chunk embedding
        train_samples: Target number of training samples
        batch_train_flush: Batch size for training sample collection
        chunk_index_path: Path to save chunk index
        chunk_trained_flag: Path to trained flag file
        faiss_lock_path: Path to FAISS lock file
        db_lock_path: Path to DB lock file
        FileLock: File lock class
        is_faiss_writer: Whether this process can write indices

    Returns:
        Trained chunk index wrapped in IndexIDMap2
    """
    texts_buf: list[str] = []
    X_train_list: list[np.ndarray] = []

    # Progress tracking
    samples_collected = 0
    _phase("IVF-PQ: learn IVF centroids and PQ codebooks")
    samples_prog = _Progress(
        f"Collecting training vectors (target={train_samples})",
        total=train_samples,
        emit_final_line=False,
        force_append=True,  # Use newlines so log scrollback captures all updates
    )

    def _flush_train(buf: list[str]) -> np.ndarray:
        """Embed buffered texts and return their embeddings."""
        nonlocal samples_collected, samples_prog
        if not buf:
            return np.zeros((0, chunk_dim), dtype="float32")

        # Suppress inner batch progress (progress_label=None) to avoid
        # overwriting the outer samples_prog line when multiple progress
        # writers compete on the same terminal line.
        X = chunk_embedder.encode(
            buf,
            progress_label=None,
            batch_size=chunk_embed_bs,
            progress_done_summary=False,
        )

        samples_collected += int(X.shape[0])
        samples_prog.done = min(train_samples, samples_collected)
        samples_prog.tick(inc=0, force=True)
        return X

    # Stream text chunks from tar files
    use_tar = tar_dir is not None or tar_manifest is not None

    if use_tar:
        tar_paths_list = list(iter_tar_paths(tar_dir, tar_manifest))
        rng = random.Random(int(os.environ.get("LITKIT_TRAIN_SEED", "314159")))
        rng.shuffle(tar_paths_list)

        _env_cap = int(os.environ.get("LITKIT_TRAIN_PER_PAPER", "0"))
        if _env_cap > 0:
            train_per_paper = _env_cap
        elif any(path.name.lower().endswith(".xml.gz") for path in tar_paths_list):
            # The annual PubMed baseline has millions of citations. Use the large-corpus
            # sampling budget without decompressing every file for a training estimate.
            train_per_paper = 8
        else:
            est_papers = 0
            for _p in tar_paths_list:
                try:
                    est_papers += count_tar_xml_members(_p)
                except Exception:
                    pass
            est_papers = max(1, est_papers)
            train_per_paper = max(8, min(64, math.ceil(train_samples / est_papers)))

        train_total = sum(int(x.shape[0]) for x in X_train_list)

        for tpath in tar_paths_list:
            for member, fobj in iter_tar_xml_streams(tpath):
                try:
                    meta = parse_xml_fileobj(
                        fobj,
                        member.name,
                        include_tables=include_tables,
                        max_table_chars=max_table_chars,
                        include_figures=include_figures,
                        max_figure_chars=max_figure_chars,
                    )
                    if not meta:
                        continue

                    chunks = [
                        text
                        for text, _ in pack_body(
                            meta, chunk_target_chars, chunk_min_chars, chunk_overlap
                        )
                    ]

                    if chunks:
                        sel = (
                            chunks
                            if len(chunks) <= train_per_paper
                            else rng.sample(chunks, train_per_paper)
                        )
                        remaining = train_samples - train_total - len(texts_buf)
                        for ch in sel[:remaining]:
                            texts_buf.append(ch)
                            if len(texts_buf) >= batch_train_flush:
                                Xb = _flush_train(texts_buf)
                                X_train_list.append(Xb)
                                train_total += int(Xb.shape[0])
                                texts_buf.clear()
                                if train_total >= train_samples:
                                    break

                    if train_total + len(texts_buf) >= train_samples:
                        break
                finally:
                    try:
                        fobj.close()
                    except Exception:
                        pass

            if train_total + len(texts_buf) >= train_samples:
                break

    # Flush remaining buffer
    if texts_buf and sum(x.shape[0] for x in X_train_list) < train_samples:
        Xb = _flush_train(texts_buf)
        X_train_list.append(Xb)
        texts_buf.clear()

    samples_prog.finish()

    def flat_fallback() -> faiss.Index:
        index = faiss.IndexIDMap2(flat_ip_index(chunk_dim))
        if is_faiss_writer:
            with FileLock(db_lock_path), FileLock(faiss_lock_path):
                ensure_parent(chunk_index_path)
                faiss_save_force(index, chunk_index_path)
                _clear_trained_flag(chunk_trained_flag)
        return index

    if not X_train_list:
        _eprint("[train] WARNING: no chunk texts found for training; falling back to FLAT index")
        return flat_fallback()

    # Prepare training data
    X_train = np.vstack(X_train_list)
    if X_train.shape[0] > train_samples:
        X_train = X_train[:train_samples]

    n_train = int(X_train.shape[0])
    _eprint(f"[train] chunk training samples: target={train_samples} collected={n_train}")

    # Training decision tree
    pq_bits = PQ_BITS
    k = 1 << pq_bits
    min_for_micro = 256
    min_for_pq = 39 * k
    m_candidate = safe_pq_m(chunk_dim, pq_m)

    # Check if we have enough data for IVF-PQ
    if n_train < max(min_for_micro, min_for_pq, 100 * m_candidate):
        _eprint(f"[train] not enough samples for IVF-PQ (n={n_train}); using FLAT IP")
        return flat_fallback()

    # Choose nlist with data-aware caps
    eff_nlist = _effective_nlist(n_train, ivf_nlist, user_forced=ivf_nlist_forced)
    max_by_samples = max(1, n_train // 40)
    if eff_nlist > max_by_samples:
        _eprint(
            f"[train] note: reducing nlist {eff_nlist} -> {max_by_samples} due to limited samples (n={n_train})"
        )
        eff_nlist = max_by_samples

    # Re-check adequacy with final nlist
    if eff_nlist < 8 or n_train < max(min_for_pq, 50 * eff_nlist, 100 * m_candidate):
        _eprint(
            f"[train] nlist/m under-sampled (n={n_train}, nlist={eff_nlist}, m={m_candidate}); using FLAT IP"
        )
        return flat_fallback()

    # Train IVF-PQ
    m = m_candidate
    if m != pq_m:
        _eprint(f"[train] note: adjusted pq_m {pq_m} -> {m} to divide dim={chunk_dim}")
    _eprint(f"[train] training IVF-PQ: nlist={eff_nlist} m={m} (dim={chunk_dim})")

    try:
        new_chunk_index = ivfpq_index(chunk_dim, nlist=eff_nlist, m=m, bits=pq_bits)

        # Suppress FAISS verbosity
        try:
            if hasattr(new_chunk_index, "verbose"):
                new_chunk_index.verbose = False
            if hasattr(faiss, "cvar") and hasattr(faiss.cvar, "verbose"):
                faiss.cvar.verbose = False
        except Exception:
            pass

        _phase("IVF-PQ: train centroids and PQ codebooks using collected embeddings")
        pulse = _Pulse(
            f"[train] IVF-PQ (nlist={eff_nlist}, m={m}): k-means/codebook fitting",
            period=float(os.environ.get("LITKIT_TRAIN_HEARTBEAT_SEC", "0.5")),
        )
        try:
            faiss.normalize_L2(X_train)
            new_chunk_index.train(X_train)
        finally:
            pulse.stop()

        # Verify training succeeded
        if not getattr(new_chunk_index, "is_trained", False):
            raise RuntimeError("IVF-PQ index not trained (is_trained=False)")

        # Set nprobe
        auto_set_nprobe(new_chunk_index, nprobe)
        chunk_index = faiss.IndexIDMap2(new_chunk_index)

    except Exception as e:
        _eprint(f"[train] WARNING: IVF-PQ training failed ({e}); falling back to FLAT")
        return flat_fallback()

    if is_faiss_writer:
        with FileLock(db_lock_path), FileLock(faiss_lock_path):
            ensure_parent(chunk_index_path)
            faiss_save_force(chunk_index, chunk_index_path)
            flag_tmp = chunk_trained_flag.with_suffix(".tmp")
            with open(flag_tmp, "w") as fh:
                json.dump(
                    {
                        "trained_on": int(time.time()),
                        "n": n_train,
                        "nlist": eff_nlist,
                        "m": m,
                    },
                    fh,
                    indent=2,
                )
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(flag_tmp, chunk_trained_flag)
            maybe_fsync_dir(chunk_trained_flag)
    return chunk_index
