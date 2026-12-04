# src/litkit/retrieval/stages.py
"""Two-stage RAG retrieval functions.

Stage 1: shortlist_papers - SPECTER2 + HNSW paper shortlisting
Stage 2: search_chunks_constrained - SBERT + IVF-PQ with lexical boost
"""
from __future__ import annotations

import logging
import os
import sqlite3
from collections import Counter
from pathlib import Path
from typing import TYPE_CHECKING, Any

import faiss
import numpy as np

from litkit.db.schema import (
    get_stage1_mode,
    optional_chunk_columns,
    optional_paper_columns,
)
from litkit.frontload.cap import cap_chunks_per_paper
from litkit.ingest.publication_types import result_fields
from litkit.index import faiss_load_cached, faiss_present_ids
from litkit.retrieval.helpers import (
    avg_chunks_for_papers,
)
from litkit.retrieval.search import faiss_search
from litkit.retrieval.lexical import (
    LexicalConfig,
    LexicalResult,
    SqliteLexicalBackend,
    find_rare_terms,
    merge_lexical_and_ann,
)
from litkit.progress import eprint as _eprint

if TYPE_CHECKING:
    from litkit.embeddings.base import Embedder


# Optional kill-switch for lexical prefilter (env var)
DISABLE_LEXICAL = os.environ.get("LITKIT_NO_LEXICAL", "0") == "1"


def shortlist_papers(
    question: str,
    k: int,
    *,
    paper_index_path: Path,
    embedder: "Embedder | None" = None,
    efsearch: int = 128,
    db_path: Path | None = None,
    connect_db=None,
) -> list[int]:
    """Stage 1: Shortlist candidate papers using the workspace's paper index.

    When the workspace uses `stage1_mode == "none"`, returns `[]` so Stage 2
    searches chunks directly. When the paper index has at most `k` documents,
    returns all present paper IDs directly so small or non-academic corpora
    never drop documents due to HNSW approximation or weak abstract similarity.

    Args:
        question: The user's question
        k: Number of papers to retrieve
        paper_index_path: Path to the paper FAISS index
        embedder: Paper embedder instance (SPECTER2 or MPNet); optional when
            `stage1_mode == "none"` or corpus size <= k
        efsearch: HNSW efSearch parameter
        db_path: Optional SQLite DB path for reading workspace `stage1_mode`
        connect_db: Optional DB connection factory (defaults to sqlite3.connect)

    Returns:
        List of paper IDs (up to k, or [] when Stage 1 is disabled)
    """
    if k <= 0:
        return []

    if db_path is not None:
        conn = connect_db(db_path) if connect_db is not None else sqlite3.connect(str(db_path))
        try:
            stage1_mode = get_stage1_mode(conn)
        finally:
            conn.close()
        if stage1_mode == "none":
            _eprint("[retrieve] papers: stage1_mode=none (skipping Stage-1 shortlist)")
            return []

    index = faiss_load_cached(paper_index_path)
    ntotal = int(getattr(index, "ntotal", 0) or 0)
    if ntotal == 0:
        return []

    if ntotal <= k:
        present = faiss_present_ids(index)
        if present is not None:
            ids = sorted(present)
            _eprint(
                f"[retrieve] papers: corpus size {len(ids)} <= top_papers={k}; "
                "passing all documents to Stage 2"
            )
            return ids

    if embedder is None:
        raise ValueError(
            "embedder is required to shortlist papers when corpus size exceeds k "
            "or the paper index lacks an ID map"
        )

    q = embedder.encode([question]).astype("float32", copy=False)
    faiss.normalize_L2(q)
    ids, _, meta = faiss_search(paper_index_path, q, k, efSearch=efsearch)
    try:
        es = meta.get("efSearch")
        if es is not None:
            _eprint(f"[retrieve] papers: HNSW efSearch={es} k={k}")
    except Exception:
        pass
    return ids


def search_chunks_constrained(
    question: str,
    candidate_papers: list[int],
    k: int,
    *,
    chunk_index_path: Path,
    db_path: Path,
    embedder: "Embedder",
    connect_db,
    load_temp_candidates,
    chunk_ids_to_paper_ids,
    overshoot: int = 20,
    nprobe: int | None = None,
    min_chunks_per_paper: float | None = None,
    lexical_cap: int | None = None,
    lexical_limit: int = 200,
    allow_global_lexical: bool | None = None,
    per_paper_cap: int = 0,
) -> tuple[list[int], dict[str, Any]]:
    """Stage 2: SBERT ANN + lexical front-loading.
    
    1) Wide ANN search (K = max(k*overshoot, 100))
    2) Optional filter to candidate_papers
    3) Front-load chunks that lexically match rare query terms
    4) Return top-k ids (lexical-first, de-duped, then ANN order)
    
    Args:
        question: The user's question
        candidate_papers: Paper IDs from Stage 1
        k: Final number of chunks to return
        chunk_index_path: Path to chunk FAISS index
        db_path: Path to SQLite database
        embedder: SBERT embedder instance
        connect_db: Function to connect to DB
        load_temp_candidates: Function to load temp candidates
        chunk_ids_to_paper_ids: Function to map chunk IDs to paper IDs
        overshoot: ANN overshoot multiplier
        nprobe: IVF nprobe parameter (None = auto)
        min_chunks_per_paper: Threshold for Stage-2 fallback
        lexical_cap: Max lexical items to include
        lexical_limit: SQL LIMIT for lexical scan
        allow_global_lexical: Allow lexical without candidate filter
        per_paper_cap: Max chunks per paper (0 = unlimited)
    
    Returns:
        (chunk_ids, meta) where meta has effective search params
    """
    enc = embedder
    q = enc.encode([question]).astype("float32", copy=False)
    faiss.normalize_L2(q)

    K = max(k * overshoot, 100)
    ids, dists, meta = faiss_search(chunk_index_path, q, K, nprobe=nprobe)
    if not ids:
        return [], meta

    db_conn = connect_db(db_path)

    try:
        cand: set[int] | None = None
        did_fallback = False

        env_thr = float(os.environ.get("LITKIT_MIN_CHUNKS_PER_PAPER", "2.0"))
        thr = float(min_chunks_per_paper) if min_chunks_per_paper is not None else env_thr
        
        if candidate_papers:
            avg_c = avg_chunks_for_papers(
                candidate_papers,
                db_path=db_path,
                connect_db=connect_db,
                load_temp_candidates=load_temp_candidates,
            )
            if avg_c >= thr:
                cand = set(candidate_papers)
            else:
                src = "param" if min_chunks_per_paper is not None else "env"
                _eprint(
                    f"[retrieve] global Stage-2 fallback: "
                    f"avg chunks/paper={avg_c:.2f} (<{thr} via {src}), "
                    f"shortlist_papers={len(candidate_papers)}, K={K}"
                )
                cand = None
            did_fallback = cand is None

        paper_by_chunk: dict[int, int] = {}

        def scoped_ann_hits(hits: list[tuple[int, float]]) -> list[tuple[int, float]]:
            if cand is None and not per_paper_cap:
                return hits
            paper_by_chunk.update(chunk_ids_to_paper_ids(db_conn, [cid for cid, _ in hits]))
            return [
                (cid, dist)
                for cid, dist in hits
                if cid in paper_by_chunk and (cand is None or paper_by_chunk[cid] in cand)
            ]

        ann_hits = list(zip(ids, dists, strict=True))
        pending_hits = []
        if cand is None and per_paper_cap and 0 < k < len(ann_hits):
            # With global scope, k distinct database-backed ANN hits suffice
            # for the merge. Resolve the rest only if the paper cap binds.
            ranked = scoped_ann_hits(ann_hits[:k])
            pending_hits = ann_hits[k:]
            if len({cid for cid, _ in ranked}) < k:
                # Missing or duplicate IDs can change the initial interleaving.
                ranked.extend(scoped_ann_hits(pending_hits))
                pending_hits = []
        else:
            ranked = scoped_ann_hits(ann_hits)

        # Lexical front-loading via modular lexical module
        force_global = (
            allow_global_lexical
            if allow_global_lexical is not None
            else os.environ.get("LITKIT_ALLOW_GLOBAL_LEXICAL", "0") == "1"
        ) or did_fallback

        if did_fallback:
            _eprint("[lexical] enabling global lexical front-load (Stage-2 fallback).")

        # Build lexical config
        lexical_config = LexicalConfig(
            enabled=not DISABLE_LEXICAL,
            cap=lexical_cap,
            limit=lexical_limit,
            allow_global=force_global,
        )

        # Find rare terms and execute lexical search
        rare_terms = find_rare_terms(question, lexical_config)
        
        lexical_result = LexicalResult()  # empty by default
        if rare_terms and lexical_config.enabled:
            # Determine scope: global if forced or candidates available
            if force_global or cand is None:
                candidate_scope = None  # global
            else:
                candidate_scope = cand
            
            # Only search if we have scope
            if candidate_scope is not None or force_global:
                backend = SqliteLexicalBackend(db_conn, load_temp_candidates)
                lexical_result = backend.search(
                    rare_terms, candidate_scope, lexical_config
                )

        # Merge lexical + ANN with cap
        LEX_CAP = lexical_cap if lexical_cap is not None else max(5, k // 3)
        out = merge_lexical_and_ann(lexical_result, ranked, k, LEX_CAP)

        # Per-paper cap
        if per_paper_cap:
            # A lexical hit can be outside the ANN pool, including when global
            # lexical search was explicitly requested for a constrained shortlist.
            missing = [cid for cid in out if cid not in paper_by_chunk]
            if missing:
                paper_by_chunk.update(chunk_ids_to_paper_ids(db_conn, missing))
                out = [cid for cid in out if cid in paper_by_chunk]
            out = cap_chunks_per_paper(out, paper_by_chunk, max_per_paper=per_paper_cap)
            selected = set(out)
            counts = Counter(paper_by_chunk[cid] for cid in out)

            def top_up(hits: list[tuple[int, float]]) -> None:
                for cid, _ in hits:
                    if len(out) >= k:
                        break
                    pid = paper_by_chunk[cid]
                    if cid not in selected and counts[pid] < per_paper_cap:
                        out.append(cid)
                        selected.add(cid)
                        counts[pid] += 1

            top_up(ranked)
            if len(out) < k and pending_hits:
                top_up(scoped_ann_hits(pending_hits))
            seen_ann = set(ids)
            for _ in range(2):
                if len(out) >= k or K >= 10000:
                    break
                if cand is not None and all(counts[pid] >= per_paper_cap for pid in cand):
                    break
                K = min(K * 2, 10000)
                more_ids, more_dists, _ = faiss_search(chunk_index_path, q, K, nprobe=nprobe)
                new_hits = [
                    (cid, dist)
                    for cid, dist in zip(more_ids, more_dists, strict=True)
                    if cid not in seen_ann
                ]
                # A full window can consist entirely of duplicate external IDs.
                if not new_hits and len(more_ids) < K:
                    break
                seen_ann.update(more_ids)
                top_up(scoped_ann_hits(new_hits))

    finally:
        db_conn.close()

    return out, meta


def get_chunks(conn, ids: list[int]) -> list[dict[str, Any]]:
    """Retrieve chunk rows joined with paper metadata.
    
    Preserves input `ids` order.
    
    Args:
        conn: SQLite connection
        ids: List of chunk IDs
    
    Returns:
        List of dicts with keys:
        id, paper_id, ord, text, paper_title, pmid, pmcid, source_path, page,
        doi, year, authors, journal, section
    """
    if not ids:
        return []
    marks = ",".join("?" for _ in ids)
    cur = conn.cursor()
    p_cols = optional_paper_columns(conn)
    c_cols = optional_chunk_columns(conn)
    cur.execute(
        f"""SELECT c.id, c.paper_id, c.ord, c.text, p.title, p.pmid, p.pmcid,
                   {p_cols['source_path']}, {c_cols['page']},
                   {p_cols['doi']}, {p_cols['year']}, {p_cols['authors']}, {p_cols['journal']},
                   {c_cols['section']}, {p_cols['article_type']}, {p_cols['publication_types']}, {p_cols['retracted']}
            FROM chunks c JOIN papers p ON p.id=c.paper_id
            WHERE c.id IN ({marks})""",
        ids,
    )
    rows = cur.fetchall()
    rowmap = {row[0]: row for row in rows}
    out = []
    for cid in ids:
        row = rowmap.get(cid)
        if not row:
            continue
        out.append({
            "id": row[0],
            "paper_id": row[1],
            "ord": row[2],
            "text": row[3],
            "paper_title": row[4] or "",
            "pmid": row[5] or "",
            "pmcid": row[6] or "",
            "source_path": row[7],
            "page": row[8],
            "doi": row[9],
            "year": row[10],
            "authors": row[11],
            "journal": row[12],
            "section": row[13],
            **result_fields(*row[14:17]),
        })
    return out
