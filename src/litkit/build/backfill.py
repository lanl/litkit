# src/litkit/build/backfill.py
"""Backfill and reconciliation functions for FAISS/SQLite consistency.

Functions:
- backfill_unindexed_vectors: Embed and add rows missing from FAISS
- reconcile_sqlite_flags_with_faiss: Sync in_index flags with FAISS state
- post_build_sanity_check: Summary report after build
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import TYPE_CHECKING

import faiss

from litkit.index import (
    add_with_ids_dedup,
    faiss_load,
    faiss_present_ids,
    faiss_save,
    faiss_save_force,
    kind_and_core,
    report_faiss_index,
)
from litkit.index.ids import copy_hnsw_without_ids
from litkit.segments.ingest import remove_obsolete_chunks
from litkit.db import mark_in_index, flush_pending_marks
from litkit.db.schema import get_stage1_mode, paper_embedding_column
from litkit.progress import eprint

if TYPE_CHECKING:
    from litkit.embeddings.base import Embedder


def backfill_unindexed_vectors(
    conn,
    paper_embedder: "Embedder | None",
    chunk_embedder: "Embedder",
    paper_index,
    chunk_index,
    *,
    paper_index_path: Path | None,
    chunk_index_path: Path,
    faiss_lock_path: Path,
    db_lock_path: Path,
    FileLock,  # class to construct locks
    batch: int = 20000,
    paper_bs: int | None = None,
    chunk_bs: int | None = None,
) -> None:
    """Embed and add any rows that exist in SQLite but were never added
    to FAISS (in_index=0).
    
    Args:
        conn: SQLite connection
        paper_embedder: Embedder for papers (SPECTER2/MPNet), or None when stage1_mode='none'
        chunk_embedder: Embedder for chunks (SBERT)
        paper_index: FAISS paper index, or None when stage1_mode='none'
        chunk_index: FAISS chunk index
        paper_index_path: Path to paper FAISS index file (or None)
        chunk_index_path: Path to chunk FAISS index file
        faiss_lock_path: Path to FAISS lock file
        db_lock_path: Path to DB lock file
        FileLock: Lock class (with context manager protocol)
        batch: Batch size for DB queries
        paper_bs: Batch size for paper embedding
        chunk_bs: Batch size for chunk embedding
    """
    cur = conn.cursor()
    recorded_text = paper_embedding_column(conn)
    paper_rows = (
        f"SELECT p.id, COALESCE({recorded_text}, ("
        "SELECT c.text FROM chunks c WHERE c.paper_id=p.id AND c.ord=-1 ORDER BY c.id DESC LIMIT 1"
        "), TRIM(COALESCE(p.title,'') || ' ' || COALESCE(p.abstract,''))) FROM papers p"
    )
    remove_obsolete_chunks(conn, chunk_index, chunk_index_path, faiss_lock_path, db_lock_path, FileLock)
    targets = []
    if paper_embedder is not None and paper_index is not None and paper_index_path is not None:
        targets.append(("papers", paper_rows, paper_index, paper_index_path, paper_embedder, paper_bs))
    targets.append(("chunks", "SELECT id, text FROM chunks", chunk_index, chunk_index_path, chunk_embedder, chunk_bs))
    for table, select, index, path, embedder, bs in targets:
        query = f"{select} WHERE in_index=0"
        rows = cur.execute(query + " ORDER BY id LIMIT ?", (batch,)).fetchall()
        if not rows:
            continue
        if not isinstance(index, faiss.IndexIDMap2):
            index = faiss.IndexIDMap2(index)
        if kind_and_core(index)[0] == "hnsw" and index.ntotal:
            present = faiss_present_ids(index) or set()
            replacing = present.intersection(row[0] for row in cur.execute(f"SELECT id FROM {table} WHERE in_index=0"))
            if replacing:
                with FileLock(faiss_lock_path):
                    copy_hnsw_without_ids(faiss.clone_index(index), index, replacing)
        pending = []
        while rows:
            ids = [row[0] for row in rows]
            texts = [row[1] for row in rows]
            if table == "papers":
                texts = [(text or "untitled").strip() for text in texts]
            vectors = embedder.encode(texts, batch_size=bs,
                                      progress_label=f"Embedding {table} (backfill, {len(texts)})")
            with FileLock(faiss_lock_path):
                first = not index.ntotal
                added, ids_added = add_with_ids_dedup(index, ids, vectors)
                if added != len(ids):
                    raise RuntimeError(f"Unable to replace every {table} vector in this backfill batch.")
                pending.extend(int(i) for i in ids_added)
                saved = faiss_save_force(index, path) if first else faiss_save(index, path)
            # Advance past unsaved IDs. They stay at zero in SQLite until a
            # durable snapshot includes them, so a restart can repeat the work.
            rows = cur.execute(query + " AND id>? ORDER BY id LIMIT ?", (ids[-1], batch)).fetchall()
            if not rows and not saved:
                with FileLock(faiss_lock_path):
                    faiss_save_force(index, path)
                saved = True
            if saved:
                with FileLock(db_lock_path):
                    mark_in_index(cur, table, pending)
                    flush_pending_marks(cur)
                    conn.commit()
                pending.clear()


def reconcile_sqlite_flags_with_faiss(
    conn, paper_index, chunk_index
) -> tuple[int, int]:
    """For each table, if FAISS lacks some IDs that SQLite thinks are in
    the index, reset those rows to in_index=0 so the normal backfill can
    re-add them.
    
    Returns:
        Tuple of (papers_reset, chunks_reset)
    """
    cur = conn.cursor()
    revised = conn.execute("SELECT 1 FROM sqlite_master WHERE name='merged_paper_revisions'").fetchone()
    resets = []
    for table, index, paper_key in (("papers", paper_index, "id"), ("chunks", chunk_index, "paper_id")):
        if index is None:
            resets.append(0)
            continue
        present = faiss_present_ids(index)
        if present is None:
            resets.append(0)
            continue
        if table == "papers" and len(present) < index.ntotal and isinstance(index, faiss.IndexIDMap2):
            # Older builds could append another graph node with the same label.
            # Re-embed the current SQLite input for every ambiguous label.
            counts = Counter(map(int, faiss.vector_to_array(index.id_map)))
            duplicates = [(i,) for i, count in counts.items() if count > 1]
            cur.execute("CREATE TABLE IF NOT EXISTS merged_paper_revisions (paper_id INTEGER PRIMARY KEY)")
            cur.executemany("INSERT OR IGNORE INTO merged_paper_revisions VALUES (?)", duplicates)
            cur.executemany("UPDATE papers SET in_index=0 WHERE id=?", duplicates)
            revised = True
        missing = [i for i, in cur.execute(f"SELECT id FROM {table} WHERE in_index=1") if i not in present]
        # After merging a revision, the numeric ID can still refer to the
        # previous vector. Only a saved replacement may mark these rows.
        query = f"SELECT id FROM {table} WHERE in_index=0"
        if revised:
            query += f" AND {paper_key} NOT IN (SELECT paper_id FROM merged_paper_revisions)"
        saved = [i for i, in cur.execute(query) if i in present]
        cur.executemany(f"UPDATE {table} SET in_index=0 WHERE id=?", ((i,) for i in missing))
        cur.executemany(f"UPDATE {table} SET in_index=1 WHERE id=?", ((i,) for i in saved))
        resets.append(len(missing))
    conn.commit()
    return resets[0], resets[1]


def post_build_sanity_check(
    conn,
    *,
    paper_index_path: Path,
    chunk_index_path: Path,
) -> None:
    """Sanity print after build: DB vs FAISS counts and index types.
    
    Args:
        conn: SQLite connection
        paper_index_path: Path to paper FAISS index file
        chunk_index_path: Path to chunk FAISS index file
    """
    # ----- papers -----
    cur = conn.cursor()
    n_db_p = cur.execute("SELECT COUNT(*) FROM papers").fetchone()[0]
    stage1_mode = get_stage1_mode(conn)
    if stage1_mode == "none":
        eprint(f"[summary] papers: stage1_mode=none (paper index disabled; db={n_db_p})")
    else:
        try:
            p_idx = faiss_load(paper_index_path)
        except Exception:
            p_idx = None
        report_faiss_index("papers", paper_index_path)

        n_in_p = cur.execute(
            "SELECT COUNT(*) FROM papers WHERE in_index=1"
        ).fetchone()[0]
        n_faiss_p = int(getattr(p_idx, "ntotal", 0) or 0)
        eprint(
            f"[summary] papers: db={n_db_p} in_index={n_in_p} "
            f"faiss_ntotal={n_faiss_p} stage1_mode={stage1_mode}"
        )

    # ----- chunks -----
    try:
        c_idx = faiss_load(chunk_index_path)
    except Exception:
        c_idx = None
    report_faiss_index("chunks", chunk_index_path)

    n_db_c = cur.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
    n_in_c = cur.execute(
        "SELECT COUNT(*) FROM chunks WHERE in_index=1"
    ).fetchone()[0]
    n_faiss_c = int(getattr(c_idx, "ntotal", 0) or 0)
    eprint(
        f"[summary] chunks: db={n_db_c} in_index={n_in_c} "
        f"faiss_ntotal={n_faiss_c}"
    )
