# src/litkit/build/ingest_loop.py
"""Tar processing loop for litkit build pipeline.

This module contains the main tar ingestion loop extracted from cli.py.
"""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import sys
import time
from collections.abc import Callable, Iterator, Sequence
from contextlib import ExitStack, nullcontext
from pathlib import Path
from types import SimpleNamespace
from typing import IO, TYPE_CHECKING

import faiss

from litkit.build.helpers import (
    article_passages,
    dedupe_chunks_with_doc_ids,
    dedupe_papers_with_doc_ids,
    paper_input,
)
from litkit.build.publication import BatchPublication
from litkit.db import already_processed as db_already_processed
from litkit.db import mark_in_index as db_mark_in_index
from litkit.db import register_file as db_register_file
from litkit.db.connection import batch_transaction, commit_transaction
from litkit.db.handoff import completed_checkpoint, merged_checkpoints, readable_database
from litkit.db.publication import read_publication
from litkit.db.queries import (
    available_citation_ids,
    consolidate_owners,
    linked_owners,
    record_citation_link,
)
from litkit.db.schema import ensure_in_index_columns, ensure_paper_embedding_column, table_columns
from litkit.db.sharding import producer_shard_lock
from litkit.embeddings.base import progress_newline as _progress_newline
from litkit.embeddings.base import progress_write as _progress_write
from litkit.index import (
    add_with_ids_dedup,
    faiss_load,
    faiss_save,
    faiss_save_force,
    make_id_selector,
    safe_remove_ids,
)
from litkit.index.ids import copy_hnsw_without_ids
from litkit.index.introspection import kind_and_core
from litkit.ingest import is_uncompressed_tar
from litkit.ingest.ingest import (
    DEFAULT_MAX_FIGURE_CHARS,
    DEFAULT_MAX_TABLE_CHARS,
    ArticleMeta,
    TarMemberMeta,
    count_tar_xml_members,
    iter_tar_xml_streams,
    parallel_iter_tar_articles,
    parse_xml_fileobj,
)
from litkit.ingest.publication_types import publication_fields, publication_source
from litkit.ingest.pubmed_bulk import record_name
from litkit.portable.record import SOURCE_SCHEMA, archive_identity, settings_record, source_record
from litkit.progress import eprint as _eprint
from litkit.segments.metadata import verify_legacy_shard

if TYPE_CHECKING:
    from litkit.embeddings.base import Embedder
    from litkit.segments import ChunkSegmentWriter, SegmentWriter


# Progress rendering defaults
TAR_RENDER_SEC = float(os.environ.get("LITKIT_TAR_RENDER_SEC", "5.0"))
TAR_RENDER_PCT_STEP = float(
    os.environ.get("LITKIT_TAR_RENDER_PCT_STEP", os.environ.get("LITKIT_TAR_RENDER_PCT_STP", "0"))
)


class _HashingReader:
    """Hash raw XML as the parser consumes a compressed archive member."""

    def __init__(self, stream):
        self.stream = stream
        self.hasher = hashlib.sha256()

    def read(self, size=-1):
        block = self.stream.read(size)
        self.hasher.update(block)
        return block

    def digest(self):
        # A recovering parser can finish before the end of malformed XML.
        while self.read(64 * 1024):
            pass
        return self.hasher.digest()


def iter_tar_articles(
    tar_path: Path,
    parse_workers: int = 8,
    *,
    include_tables: bool = False,
    max_table_chars: int = DEFAULT_MAX_TABLE_CHARS,
    include_figures: bool = False,
    max_figure_chars: int = DEFAULT_MAX_FIGURE_CHARS,
    legacy_member: Callable[[str, IO[bytes]], bool] | None = None,
) -> Iterator[tuple[TarMemberMeta, ArticleMeta]]:
    """Unified iterator over articles in a tar file.

    For uncompressed .tar files (when parse_workers > 1), uses parallel XML parsing.
    For compressed .tar.gz/.tar.bz2 files, uses sequential parsing.

    Yields:
        (member_meta, article_meta) tuples where:
        - member_meta has .name, .size, .mtime attributes
        - article_meta is the parsed ArticleMeta dict
    """
    from litkit.progress import is_quiet

    use_parallel = legacy_member is None and parse_workers > 1 and is_uncompressed_tar(tar_path)

    if use_parallel:
        if not is_quiet():
            _eprint(
                f"[scan] using parallel XML parsing ({parse_workers} workers) for {tar_path.name}"
            )
        for member_meta, article_meta in parallel_iter_tar_articles(
            tar_path,
            workers=parse_workers,
            include_tables=include_tables,
            max_table_chars=max_table_chars,
            include_figures=include_figures,
            max_figure_chars=max_figure_chars,
        ):
            yield member_meta, article_meta
    else:
        # Sequential path for compressed tars (or when parallel disabled)
        for tarinfo, fobj in iter_tar_xml_streams(tar_path, legacy_member=legacy_member):
            try:
                reader = _HashingReader(fobj)
                article_meta = parse_xml_fileobj(
                    reader,
                    tarinfo.name,
                    include_tables=include_tables,
                    max_table_chars=max_table_chars,
                    include_figures=include_figures,
                    max_figure_chars=max_figure_chars,
                )
                if article_meta is not None:
                    member_meta = TarMemberMeta(
                        name=tarinfo.name,
                        size=int(getattr(tarinfo, "size", 0)),
                        mtime=float(getattr(tarinfo, "mtime", 0.0) or 0.0),
                        content_sha256=reader.digest(),
                        bulk_record=getattr(tarinfo, "bulk_record", False),
                    )
                    yield member_meta, article_meta
            finally:
                try:
                    fobj.close()
                except Exception:
                    pass


def _find_paper(cur, pmcid, pmid, path, *, merged=False):
    # Older main databases may have no embedding_text column.
    fields = "p.doc_id, p.pmid, p.pmcid" if merged else "p.id, p.doc_id, p.embedding_text"
    for column, value in (("pmcid", pmcid), ("pmid", pmid)):
        if value:
            row = cur.execute(
                f"SELECT {fields} FROM papers p WHERE p.{column}=? AND p.{column}<>''", (value,)
            ).fetchone()
            if row:
                return row
    return cur.execute(
        f"SELECT {fields} FROM files f JOIN papers p ON p.id=f.paper_id WHERE f.path=?", (path,)
    ).fetchone()


def _stage_index(cur, table, index, path, ids, vectors, removed, *, rebuild):
    """Stage the FAISS snapshot selected by its save throttle before committing the rows."""
    if not ids:
        return index, None, 0
    if not isinstance(index, faiss.IndexIDMap2):
        index = faiss.IndexIDMap2(index)
    force = not index.ntotal or bool(removed)
    is_hnsw = kind_and_core(index)[0] == "hnsw"
    if removed:
        stale = removed if rebuild else removed.union(ids)
        if is_hnsw:
            # A saved graph cannot remove nodes in place. Build a replacement
            # only when a retired ID is already in the graph.
            if not stale.isdisjoint(faiss.vector_to_array(index.id_map)):
                replacement = faiss.clone_index(index)
                copy_hnsw_without_ids(index, replacement, stale)
                index = replacement
        else:
            safe_remove_ids(index, make_id_selector(sorted(stale)))
    added, ids_added = add_with_ids_dedup(
        index, ids, vectors, skip_dedup=rebuild or bool(removed) or is_hnsw
    )
    save = faiss_save_force if force else faiss_save
    if (added or removed) and save(index, path):
        db_mark_in_index(cur, table, [int(i) for i in ids_added])
        return index, path, added
    return index, None, added


def process_tar_files(
    *,
    tar_paths: Sequence[Path],
    conn: sqlite3.Connection,
    # Embedders
    paper_embedder: Embedder | None,
    chunk_embedder: Embedder,
    # Indices (mutable, returned)
    paper_index: faiss.Index | None,
    chunk_index: faiss.Index,
    # Segment writers (producer mode)
    paper_seg_writer: SegmentWriter | None,
    chunk_seg_writer: ChunkSegmentWriter | None,
    # Paths
    ckpt_path: Path,
    ckpt_lock: Path,
    faiss_lock: Path,
    db_lock: Path,
    paper_index_path: Path,
    chunk_index_path: Path,
    sqlite_dir: Path,
    # Lock factory
    FileLock: type,
    # Build flags
    rebuild: bool,
    embed_producer: bool,
    faiss_writer: bool,
    strict_ingest: bool,
    # Batching config
    paper_batch: int,
    chunk_batch: int,
    ckpt_every: int,
    paper_embed_bs: int,
    chunk_embed_bs: int,
    # Chunking config
    chunk_target_chars: int,
    chunk_min_chars: int,
    chunk_overlap: int,
    # Checkpoint shard ID (None for single-node/consumer)
    ckpt_shard_id: int | None,
    # Parse workers
    parse_workers: int,
    include_tables: bool = False,
    max_table_chars: int = DEFAULT_MAX_TABLE_CHARS,
    include_figures: bool = False,
    max_figure_chars: int = DEFAULT_MAX_FIGURE_CHARS,
    publication_manifest: Path | None = None,
    _producer_locked: bool = False,
) -> tuple[faiss.Index | None, faiss.Index, int, int]:
    """Process tar files and ingest articles into DB and indices.

    This is the main tar processing loop extracted from cli.py's build_or_update_indices().

    Args:
        tar_paths: Sequence of tar file paths to process
        conn: SQLite connection (already open)
        paper_embedder: Embedder for paper abstracts (SPECTER2)
        chunk_embedder: Embedder for chunks (SBERT)
        paper_index: FAISS paper index (mutable)
        chunk_index: FAISS chunk index (mutable)
        paper_seg_writer: Segment writer for papers (producer mode)
        chunk_seg_writer: Segment writer for chunks (producer mode)
        ckpt_path: Path to checkpoint file
        ckpt_lock: Path to checkpoint lock file
        faiss_lock: Path to FAISS lock file
        db_lock: Path to DB lock file
        paper_index_path: Path to save paper index
        chunk_index_path: Path to save chunk index
        sqlite_dir: Directory containing SQLite DB
        FileLock: Lock class to use (runtime-bound)
        rebuild: Whether this is a rebuild (skip already_processed checks)
        embed_producer: Whether in producer mode (write segments, not FAISS)
        faiss_writer: Whether in writer mode (mutate FAISS directly)
        strict_ingest: Whether to fail fast on ingest errors
        paper_batch: Batch size for paper embeddings
        chunk_batch: Batch size for chunk embeddings
        ckpt_every: Checkpoint frequency (members)
        paper_embed_bs: Batch size for paper embedder.encode()
        chunk_embed_bs: Batch size for chunk embedder.encode()
        chunk_target_chars: Target characters per chunk
        chunk_min_chars: Minimum characters per chunk
        chunk_overlap: Overlap characters between chunks
        ckpt_shard_id: Shard ID for per-shard checkpoints (None for shared)
        parse_workers: Number of parallel XML parsing workers

    Returns:
        Tuple of (paper_index, chunk_index, papers_added_total, chunks_added_total)
        Indices may be wrapped in IDMap2 during processing.

    A failed FAISS write can partially mutate a nonempty index. Discard those
    handles and reopen the saved indexes before retrying. The writer CLI also
    reconciles and backfills any earlier batches whose saves were throttled.
    """
    cur = conn.cursor()
    supplied_indexes = (paper_index, chunk_index)

    # A batch that spilled from the page cache to the database file would hold an
    # EXCLUSIVE lock until its commit, locking searches out through the embedding. Keep
    # it in memory until the batch commits (#13). A producer's tar can be large, and no
    # one else reads its shard database.
    if not embed_producer:
        conn.execute("PRAGMA cache_spill=OFF")

    if embed_producer and (
        chunk_seg_writer is None or (paper_embedder is not None and paper_seg_writer is None)
    ):
        raise ValueError(
            "Producer mode requires chunk (and paper when Stage 1 is enabled) segment writers"
        )
    # Buffers for batch processing
    paper_ids_buf: list[int] = []
    paper_texts_buf: list[str] = []
    paper_doc_ids_buf: list[str] = []  # Track doc_ids for content-addressed segments
    chunk_ids_buf: list[int] = []
    chunk_texts_buf: list[str] = []
    chunk_paper_doc_ids_buf: list[str] = []  # Track parent paper doc_ids for chunks
    chunk_ords_buf: list[int] = []  # Track chunk ordinals within papers

    papers_added_total = 0
    chunks_added_total = 0

    manifest_articles = {}
    if publication_manifest is not None:
        with Path(publication_manifest).open(encoding="utf-8") as source:
            manifest_articles = json.load(source)["articles"]
        if not isinstance(manifest_articles, dict):
            raise ValueError("Expected text-fetch workspace metadata with an articles mapping")

    replaced_papers: set[int] = set()
    replaced_chunks: set[int] = set()
    retired_papers: set[int] = set()
    revised_shard_papers: set[int] = set()

    pending_refreshes = 0

    def refresh_known_member(path, member, meta, manifest_article):
        """Apply a sidecar change without rewriting text, chunk IDs or vectors."""
        nonlocal pending_refreshes, has_refresh_table
        source = publication_source(path, member.content_sha256)
        select = (
            "SELECT p.id, p.article_type, p.publication_types, p.retracted "
            "FROM files f JOIN papers p ON p.id=f.paper_id WHERE f.path=? AND p.publication_source=?"
        )
        local = cur.execute(select, (path, source)).fetchone()
        remote = merged.execute(select, (path, source)).fetchone() if merged_has_types else None
        if local is None and remote is None:
            return
        fields = publication_fields(meta, manifest_article)
        # A detached shard may already hold a newer, unconsumed refresh.
        # Compare against it even when the manifest changes back to the value
        # that the main DB still reports.
        queued = None
        if embed_producer and has_refresh_table:
            queued = cur.execute(
                "SELECT article_type, types, retracted FROM publication_refreshes "
                "WHERE path=? AND source=? AND sequence>?",
                (path, source, merged_sequence),
            ).fetchone()
        if queued is not None:
            if queued == fields:
                return
        elif all(row is None or row[1:] == fields for row in (local, remote)):
            return
        if embed_producer:
            publication.reserve()
        if not conn.in_transaction:
            conn.execute("BEGIN")
        if local is not None:
            cur.execute(
                "UPDATE papers SET article_type=?, publication_types=?, retracted=? WHERE id=?",
                (*fields, local[0]),
            )
        if embed_producer:
            if not has_refresh_table:
                cur.execute(
                    "CREATE TABLE publication_refreshes (path TEXT PRIMARY KEY, source BLOB NOT NULL, "
                    "article_type TEXT, types TEXT, retracted INTEGER, sequence INTEGER)"
                )
                cur.execute(
                    "CREATE INDEX publication_refresh_sequence ON publication_refreshes(sequence)"
                )
                has_refresh_table = True
            cur.execute(
                "INSERT OR REPLACE INTO publication_refreshes VALUES (?,?,?,?,?,?)",
                (path, source, *fields, publication.checkpoint.get("segment_sequence", 0) + 1),
            )
        pending_refreshes += 1

    def flush_batch(tar: str, members: int) -> None:
        nonlocal paper_index, chunk_index, papers_added_total, chunks_added_total, pending_refreshes
        if not (paper_ids_buf or chunk_ids_buf):
            if pending_refreshes and embed_producer:
                publication.publish(tar, members, lambda paper_dir, chunk_dir: (None, None))
                pending_refreshes = 0
                return
            if publication.token is not None:
                publication.discard_uncommitted()
            pending_refreshes = 0
            commit_transaction(conn)
            publication.checkpoint_tar(tar, members)
            return

        pids, texts, doc_ids = dedupe_papers_with_doc_ids(
            paper_ids_buf, paper_texts_buf, paper_doc_ids_buf, keep_last=True
        )
        if retired_papers:
            survivors = [
                (i, t, d)
                for i, t, d in zip(pids, texts, doc_ids, strict=True)
                if i not in retired_papers
            ]
            pids, texts, doc_ids = ([row[k] for row in survivors] for k in range(3))
        cids, passages, parents, ords = dedupe_chunks_with_doc_ids(
            chunk_ids_buf, chunk_texts_buf, chunk_paper_doc_ids_buf, chunk_ords_buf
        )
        if replaced_chunks:
            current = [
                (i, t, d, o)
                for i, t, d, o in zip(cids, passages, parents, ords, strict=True)
                if i not in replaced_chunks
            ]
            cids, passages, parents, ords = map(list, zip(*current, strict=True))

        papers_added, chunks_added = len(pids), len(cids)
        if embed_producer or faiss_writer:
            embed_start = time.monotonic()
            xp = (
                paper_embedder.encode(
                    texts,
                    progress_label=f"Embedding papers (batch of {len(texts)})",
                    batch_size=paper_embed_bs,
                    progress_done_summary=False,
                )
                if (pids and paper_embedder is not None)
                else None
            )
            xc = chunk_embedder.encode(
                passages,
                progress_label=f"Embedding chunks (batch of {len(passages)})",
                batch_size=chunk_embed_bs,
                progress_done_summary=False,
            )
            write_start = time.monotonic()

        if embed_producer:
            # Chunk rowids increase across commits, including when a revision
            # replaces old rows. The checkpoint also survives shard handoff.
            sequence = max(
                max(cids, default=0), publication.checkpoint.get("segment_sequence", 0) + 1
            )
            if revised_shard_papers:
                # Only replay metadata for revisions produced since the last
                # merge. A retained shard may be merged more than once.
                conn.execute(
                    "CREATE TABLE IF NOT EXISTS producer_revisions "
                    "(paper_id INTEGER PRIMARY KEY, sequence INTEGER NOT NULL)"
                )
                conn.executemany(
                    "INSERT OR REPLACE INTO producer_revisions VALUES (?, ?)",
                    ((pid, sequence) for pid in revised_shard_papers),
                )

            def stage_segments(paper_dir, chunk_dir):
                return (
                    (
                        paper_seg_writer.stage(
                            paper_dir, doc_ids=doc_ids, vecs=xp, sequence=sequence, texts=texts
                        )
                        if (pids and paper_seg_writer is not None)
                        else None
                    ),
                    (
                        chunk_seg_writer.stage(
                            chunk_dir,
                            paper_doc_ids=parents,
                            ords=ords,
                            vecs=xc,
                            sequence=sequence,
                            texts=passages,
                        )
                        if cids
                        else None
                    ),
                )

            publication.publish(tar, members, stage_segments)
            _eprint(
                f"[cycle] docs={len(pids)} chunks={len(cids)} | "
                f"embed={write_start - embed_start:.1f}s publish={time.monotonic() - write_start:.2f}s"
            )
        elif faiss_writer:
            touched_indexes = []

            def stage_indexes(paper_dir, chunk_dir):
                nonlocal paper_index, chunk_index, papers_added, chunks_added
                paper_file = None
                if pids and paper_index is not None:
                    touched_indexes.append((supplied_indexes[0], paper_index, paper_index.ntotal))
                    paper_index, paper_file, papers_added = _stage_index(
                        cur,
                        "papers",
                        paper_index,
                        paper_dir / paper_index_path.name,
                        pids,
                        xp,
                        replaced_papers,
                        rebuild=rebuild,
                    )
                else:
                    papers_added = 0
                if cids:
                    touched_indexes.append((supplied_indexes[1], chunk_index, chunk_index.ntotal))
                chunk_index, chunk_file, chunks_added = _stage_index(
                    cur,
                    "chunks",
                    chunk_index,
                    chunk_dir / chunk_index_path.name,
                    cids,
                    xc,
                    replaced_chunks,
                    rebuild=rebuild,
                )
                return paper_file, chunk_file

            with FileLock(db_lock), FileLock(faiss_lock):
                try:
                    publication.publish(tar, members, stage_indexes)
                except BaseException:
                    # FAISS has no rollback for a partially modified HNSW or
                    # IVF index. Never accept those handles for another batch.
                    for supplied, working, count in touched_indexes:
                        if count == 0:
                            working.reset()
                        else:
                            # Newer FAISS wrappers reject unknown attributes on
                            # an Index, which would replace the batch's error.
                            object.__setattr__(supplied, "_litkit_failed_batch", True)
                    raise
        else:
            commit_transaction(conn)
            publication.checkpoint_tar(tar, members)
        papers_added_total += papers_added
        chunks_added_total += chunks_added
        for buf in (
            paper_ids_buf,
            paper_texts_buf,
            paper_doc_ids_buf,
            chunk_ids_buf,
            chunk_texts_buf,
            chunk_paper_doc_ids_buf,
            chunk_ords_buf,
        ):
            buf.clear()
        retired_papers.clear()
        replaced_papers.clear()
        replaced_chunks.clear()
        pending_refreshes = 0
        revised_shard_papers.clear()

    def process_tar(tpath: Path) -> None:
        provenance = None
        try:
            initial_identity = archive_identity(tpath)
        except FileNotFoundError:
            initial_identity = None
        source_settings = settings_record(
            chunk_target_chars,
            chunk_min_chars,
            chunk_overlap,
            include_tables,
            max_table_chars,
            paper_embedder,
            chunk_embedder,
            include_figures=include_figures,
            max_figure_chars=max_figure_chars,
        )
        rebuilding_tar = str(tpath) in rebuild_tars
        # Number of *persisted* members previously processed for this tar shard
        start_persisted = int(ckpt_stream.get(str(tpath), 0))
        processed_count = start_persisted  # increments after each successfully handled member
        persisted_count = start_persisted  # last value safely fsynced via commit + checkpoint

        def flush_tar_batch(members):
            if initial_identity is not None and archive_identity(tpath) != initial_identity:
                raise ValueError(f"Source changed while ingesting {tpath}")
            flush_batch(str(tpath), members)

        # Set LITKIT_TAR_PRESCAN=0 to skip counting members
        total_members = (
            count_tar_xml_members(tpath)
            if not tpath.name.lower().endswith(".xml.gz")
            and os.environ.get("LITKIT_TAR_PRESCAN", "1") == "1"
            else None
        )

        if total_members is not None:
            _eprint(
                f"[scan] shard {tpath} (resume=#{start_persisted}{'' if total_members is None else f', total≈{total_members}'})"
            )

        # ---- compact single-line progress for large shards ----
        start_ts = time.time()
        last_render = 0.0
        render_every = TAR_RENDER_SEC
        render_pct_step = TAR_RENDER_PCT_STEP
        next_pct = 0.0  # next threshold to print (0, 1, 2, ... if step=1)

        # For instantaneous rate calculation
        last_render_count = start_persisted
        last_render_ts = start_ts

        def _render(force: bool = False):
            nonlocal last_render, next_pct, last_render_count, last_render_ts
            now = time.time()
            done = processed_count

            # time gate
            if not force and (now - last_render) < render_every:
                # allow percent gate to break the time gate if we crossed a threshold
                if not (render_pct_step > 0 and total_members):
                    return

            # percent gate (optional)
            if (not force) and render_pct_step > 0 and total_members:
                cur_pct = 100.0 * done / max(1, total_members)
                if cur_pct + 1e-9 < next_pct and (now - last_render) < render_every:
                    return
                while cur_pct + 1e-9 >= next_pct:
                    next_pct += render_pct_step

            elapsed = max(1e-3, now - start_ts)
            avg_rate = done / elapsed

            # Instantaneous rate from delta since last render
            delta_time = now - last_render_ts
            delta_count = done - last_render_count
            if delta_time > 0.1 and delta_count >= 0:
                inst_rate = delta_count / delta_time
            else:
                inst_rate = avg_rate  # Fall back if no meaningful delta

            total_str = str(total_members) if total_members is not None else "?"
            pct_str = f"  ({100.0*done/total_members:.1f}%)" if total_members else ""
            msg = (
                f"[progress] [scan] {tpath.name}: {done}/{total_str}{pct_str}"
                f"  {inst_rate:.1f}/s now, {avg_rate:.1f}/s avg"
            )
            # Print scan progress as a discrete line to avoid fighting with other
            # in-place tickers (embedder, heartbeats).
            _progress_newline(sys.stderr)
            _progress_write(msg, sys.stderr)
            _progress_newline(sys.stderr)

            # Update tracking for next instantaneous calculation
            last_render_count = done
            last_render_ts = now
            last_render = now

        # show initial 0/N state (or ? if unknown)
        _render(force=True)

        # Skip exactly 'start_persisted' members (they are guaranteed persisted)
        skipped = 0

        # Use iter_tar_articles for parallel XML parsing (--parse-workers)
        with batch_transaction(conn):
            for m, meta in iter_tar_articles(
                tpath,
                parse_workers=parse_workers,
                include_tables=include_tables,
                max_table_chars=max_table_chars,
                include_figures=include_figures,
                max_figure_chars=max_figure_chars,
            ):
                f = f"tar://{tpath}!/{record_name(m,meta)}"
                if getattr(m, "bulk_record", False):
                    # The quick tar-header count omits siblings in an XML member.
                    total_members = None
                manifest_article = manifest_articles.get(m.name.removeprefix("./"))
                st = SimpleNamespace(
                    st_size=int(getattr(m, "size", 0)),
                    content_sha256=m.content_sha256 if getattr(m, "bulk_record", False) else None,
                    st_mtime=float(getattr(m, "mtime", 0.0) or 0.0),
                )

                if skipped < start_persisted and st.content_sha256:
                    # Older checkpoints counted whole XML members. Validate each bulk PMID before
                    # skipping its position, including when a distribution was revised or reordered.
                    local = db_already_processed(cur, f, st)
                    remote = merged_has_file_hash and db_already_processed(
                        merged, f, st, require_indexed=True
                    )
                    if not (local or remote):
                        start_persisted = processed_count = persisted_count = skipped
                if skipped < start_persisted:
                    if manifest_article is not None and meta is not None:
                        refresh_known_member(f, m, meta, manifest_article)
                        if pending_refreshes >= ckpt_every:
                            flush_tar_batch(start_persisted)
                    skipped += 1
                    if skipped == start_persisted:
                        _render(force=True)  # render resume point
                    continue

                # ═══════════════════════════════════════════════════════════════════
                # FAST PATH - No savepoint overhead for already-processed or unparsable
                # ═══════════════════════════════════════════════════════════════════

                # inline heartbeat/progress refresh
                _render()

                # Fast path 1: already processed (vast majority in --update mode)
                if not rebuilding_tar:
                    known = db_already_processed(cur, f, st)
                    if (
                        not known
                        and merged is not None
                        and (not st.content_sha256 or merged_has_file_hash)
                        and db_already_processed(merged, f, st, require_indexed=True)
                    ):
                        known = not cur.execute("SELECT 1 FROM files WHERE path=?", (f,)).fetchone()
                    if known:
                        if manifest_article is not None and meta is not None:
                            refresh_known_member(f, m, meta, manifest_article)
                            if pending_refreshes >= ckpt_every:
                                flush_tar_batch(processed_count + 1)
                        processed_count += 1
                        continue

                # Fast path 2: unparsable XML (meta is None)
                if meta is None:
                    processed_count += 1
                    continue

                # ═══════════════════════════════════════════════════════════════════
                # SLOW PATH - Savepoint-protected writes
                # ═══════════════════════════════════════════════════════════════════

                if provenance is None:
                    if initial_identity is None:
                        raise ValueError(f"Source appeared after ingestion began: {tpath}")
                    provenance = source_record(tpath, source_settings, expected=initial_identity)
                    conn.execute(SOURCE_SCHEMA)

                # Snapshot buffer lengths BEFORE processing so we can truncate on rollback
                buf_snapshot = (
                    len(paper_ids_buf),
                    len(paper_texts_buf),
                    len(paper_doc_ids_buf),
                    len(chunk_ids_buf),
                    len(chunk_texts_buf),
                    len(chunk_paper_doc_ids_buf),
                    len(chunk_ords_buf),
                )

                if embed_producer or faiss_writer:
                    publication.reserve()
                if not conn.in_transaction:
                    conn.execute("BEGIN")
                conn.execute("SAVEPOINT member_sp")
                try:
                    # ---------- BEGIN INGEST BODY ----------
                    pmcid = (meta["pmcid"] or "").strip()
                    pmid = (meta["pmid"] or "").strip()

                    # Content-addressed doc_id: use DB's canonical doc_id when reusing
                    # an existing paper row.
                    supplied_link = bool(pmid and pmcid)
                    local_owners, new_link = linked_owners(
                        cur, pmid, pmcid, meta.get("doi"), merged=merged
                    )
                    retired = None
                    if len(local_owners) == 2:
                        retired = consolidate_owners(
                            cur, local_owners, queue_vectors=not (faiss_writer or embed_producer)
                        )
                    existing_row = _find_paper(cur, pmcid, pmid, f)
                    canonical = None
                    if existing_row is None and merged is not None:
                        canonical = _find_paper(merged, pmcid, pmid, f, merged=True)
                        if canonical:
                            doc_id, known_pmid, known_pmcid = canonical
                            pmid, pmcid = known_pmid or pmid, known_pmcid or pmcid
                            existing_row = cur.execute(
                                "SELECT id, doc_id, embedding_text FROM papers WHERE doc_id=? AND doc_id<>''",
                                (doc_id,),
                            ).fetchone()
                            if existing_row is None:
                                # A retained shard can know this paper under another
                                # archive path and only one of its two citation IDs.
                                local = _find_paper(cur, known_pmcid, known_pmid, doc_id)
                                if local:
                                    owner = _find_paper(merged, None, None, local[1], merged=True)
                                    if owner is None or owner[0] == doc_id:
                                        existing_row = local

                    if existing_row:
                        pid, existing_doc_id, previous_text = existing_row
                        if existing_doc_id:
                            canon_doc_id = existing_doc_id
                        else:
                            canon_doc_id = str(f)
                            cur.execute(
                                "UPDATE papers SET doc_id = ? WHERE id = ?", (canon_doc_id, pid)
                            )
                    else:
                        canon_doc_id = canonical[0] if canonical and canonical[0] else f
                    shard_revision = embed_producer and (
                        existing_row is not None or canonical is not None
                    )
                    if shard_revision and not supplied_link:
                        pmid, pmcid = available_citation_ids(canon_doc_id, pmid, pmcid, cur, merged)
                    if not existing_row:
                        cur.execute(
                            "INSERT INTO papers(doc_id, pmid, pmcid, doi, year, authors, journal, title, abstract, source_path) "
                            "VALUES (?,?,?,?,?,?,?,?,?,?)",
                            (
                                canon_doc_id,
                                pmid,
                                pmcid,
                                meta.get("doi"),
                                meta.get("year"),
                                meta.get("authors"),
                                meta.get("journal"),
                                meta["title"],
                                meta["abstract"],
                                meta.get("source_path"),
                            ),
                        )
                        pid = cur.lastrowid

                    ta_ab = paper_input(meta)
                    old_ids = []
                    keep_full_text = bool(
                        existing_row
                        and meta.get("text_source") == "pubmed"
                        and cur.execute(
                            """SELECT 1 FROM papers p WHERE p.id=? AND
                          (p.text_source='jats-full-text' OR (p.text_source IS NULL AND EXISTS
                          (SELECT 1 FROM chunks c WHERE c.paper_id=p.id AND c.ord>=0
                           AND coalesce(c.section,'')!='Abstract')))""",
                            (pid,),
                        ).fetchone()
                    )
                    reuse_embedding = keep_full_text
                    if existing_row and not keep_full_text:
                        if previous_text is None:
                            prior = cur.execute(
                                "SELECT text FROM chunks WHERE paper_id=? AND ord=-1 ORDER BY id DESC LIMIT 1",
                                (pid,),
                            ).fetchone()
                            previous_text = prior[0] if prior else None
                        reuse_embedding = previous_text == ta_ab and retired is None
                        old_ids = [
                            row[0]
                            for row in cur.execute("SELECT id FROM chunks WHERE paper_id=?", (pid,))
                        ]
                        cur.execute("DELETE FROM chunks WHERE paper_id=?", (pid,))
                        if not reuse_embedding:
                            cur.execute("UPDATE papers SET in_index=0 WHERE id=?", (pid,))

                    if existing_row and not embed_producer:
                        # The SQLite-only worker cannot publish FAISS changes. Record
                        # retirements in the same transaction as their replacements.
                        cur.execute(
                            "CREATE TABLE IF NOT EXISTS merged_paper_revisions (paper_id INTEGER PRIMARY KEY)"
                        )
                        cur.execute(
                            "INSERT OR IGNORE INTO merged_paper_revisions VALUES (?)", (pid,)
                        )
                        if old_ids and not faiss_writer:
                            cur.execute(
                                "CREATE TABLE IF NOT EXISTS obsolete_chunk_vectors (id INTEGER PRIMARY KEY)"
                            )
                            cur.executemany(
                                "INSERT OR IGNORE INTO obsolete_chunk_vectors VALUES (?)",
                                ((i,) for i in old_ids),
                            )

                    if new_link:
                        record_citation_link(cur, pid)
                    elif merged_has_links and (pmid or pmcid):
                        # This producer has seen the published link. Its new archive
                        # can revise the linked paper with either identifier alone.
                        if merged.execute(
                            "SELECT 1 FROM papers p JOIN paper_citation_links l ON l.paper_id=p.id "
                            "WHERE (p.pmid=? AND p.pmid<>'') OR (p.pmcid=? AND p.pmcid<>'')",
                            (pmid, pmcid),
                        ).fetchone():
                            record_citation_link(cur, pid)

                    db_register_file(cur, str(f), pid, st)
                    if provenance:
                        cur.execute(
                            "INSERT OR IGNORE INTO build_sources VALUES (?,?,?,?)", provenance
                        )
                    if keep_full_text:
                        # PubMed-only records supplement the existing full text. Keep its
                        # passages, source-bound license/status, and existing FAISS labels.
                        cur.execute(
                            """UPDATE papers SET pmid=coalesce(nullif(pmid,''),?),
                            pmcid=coalesce(nullif(pmcid,''),?), doi=coalesce(nullif(doi,''),?),
                            authors=coalesce(nullif(authors,''),?), journal=coalesce(nullif(journal,''),?),
                            year=coalesce(year,?) WHERE id=?""",
                            (
                                pmid,
                                pmcid,
                                meta.get("doi"),
                                meta.get("authors"),
                                meta.get("journal"),
                                meta.get("year"),
                                pid,
                            ),
                        )
                    else:
                        # Another shard may have installed a different version
                        # since this retained shard last embedded the paper.
                        if paper_embedder is not None and (not reuse_embedding or shard_revision):
                            paper_ids_buf.append(pid)
                            paper_texts_buf.append(ta_ab)
                            paper_doc_ids_buf.append(canon_doc_id)
                        if existing_row or shard_revision:
                            if not shard_revision and not supplied_link:
                                pmid, pmcid = available_citation_ids(
                                    canon_doc_id, pmid, pmcid, cur, merged
                                )
                            cur.execute(
                                "UPDATE papers SET title=?, abstract=?, source_path=?, embedding_text=?, "
                                "doi=COALESCE(NULLIF(?, ''), doi), "
                                "year=COALESCE(?, year), "
                                "authors=COALESCE(NULLIF(?, ''), authors), "
                                "journal=COALESCE(NULLIF(?, ''), journal), "
                                "pmid=COALESCE(NULLIF(pmid,''),?), pmcid=COALESCE(NULLIF(pmcid,''),?) WHERE id=?",
                                (
                                    meta["title"],
                                    meta["abstract"],
                                    meta.get("source_path"),
                                    ta_ab,
                                    meta.get("doi"),
                                    meta.get("year"),
                                    meta.get("authors"),
                                    meta.get("journal"),
                                    pmid,
                                    pmcid,
                                    pid,
                                ),
                            )
                        else:
                            cur.execute(
                                "UPDATE papers SET embedding_text=? WHERE id=?", (ta_ab, pid)
                            )

                        cur.execute(
                            "UPDATE papers SET license=?,license_url=?,build_member=?,text_source=? WHERE id=?",
                            (
                                meta.get("license"),
                                meta.get("license_url"),
                                f,
                                meta.get("text_source"),
                                pid,
                            ),
                        )
                        bibliography = meta.get("references")
                        cur.execute(
                            "UPDATE papers SET references_json=?, publication_source=?, article_type=?, "
                            "publication_types=?, retracted=? WHERE id=?",
                            (
                                (
                                    json.dumps(bibliography, ensure_ascii=False)
                                    if bibliography is not None
                                    else None
                                ),
                                publication_source(f, m.content_sha256),
                                *publication_fields(meta, manifest_article),
                                pid,
                            ),
                        )
                        if has_refresh_table:
                            cur.execute("DELETE FROM publication_refreshes WHERE path=?", (f,))
                        for ord_i, text_i, page, section, refs in article_passages(
                            meta, ta_ab, chunk_target_chars, chunk_min_chars, chunk_overlap
                        ):
                            cur.execute(
                                "INSERT INTO chunks(paper_id, ord, text, page, section, cited_refs) VALUES (?,?,?,?,?,?)",
                                (
                                    pid,
                                    ord_i,
                                    text_i,
                                    page,
                                    section,
                                    json.dumps(refs) if refs else None,
                                ),
                            )
                            cid = cur.lastrowid
                            chunk_ids_buf.append(cid)
                            chunk_texts_buf.append(text_i)
                            chunk_paper_doc_ids_buf.append(canon_doc_id)
                            chunk_ords_buf.append(ord_i)

                    # ---------- END INGEST BODY ----------

                    conn.execute("RELEASE SAVEPOINT member_sp")
                    if retired:
                        loser, obsolete = retired
                        retired_papers.add(loser)
                        replaced_papers.add(loser)
                        replaced_chunks.update(obsolete)
                        revised_shard_papers.discard(loser)
                    if existing_row and not reuse_embedding:
                        # A saved ID alone cannot distinguish two revisions after restart.
                        replaced_papers.add(pid)
                    replaced_chunks.update(old_ids)
                    if shard_revision:
                        revised_shard_papers.add(pid)

                except Exception as e:
                    _eprint(f"[ingest] ERROR tar://{tpath}!/{m.name}: {e.__class__.__name__}: {e}")
                    if not conn.in_transaction:
                        # SQLite rolled back the whole batch (disk full, I/O error): the
                        # members before this one are gone but still in the buffers (#13)
                        raise
                    # Rollback ONLY this member's changes via savepoint
                    conn.execute("ROLLBACK TO SAVEPOINT member_sp")
                    conn.execute("RELEASE SAVEPOINT member_sp")

                    # Truncate in-memory buffers back to pre-member state
                    (p_len, pt_len, pd_len, c_len, ct_len, cp_len, co_len) = buf_snapshot
                    del paper_ids_buf[p_len:]
                    del paper_texts_buf[pt_len:]
                    del paper_doc_ids_buf[pd_len:]
                    del chunk_ids_buf[c_len:]
                    del chunk_texts_buf[ct_len:]
                    del chunk_paper_doc_ids_buf[cp_len:]
                    del chunk_ords_buf[co_len:]

                    if strict_ingest:
                        raise

                    # Mark-and-skip: log failure and continue
                    try:
                        failure_log = sqlite_dir / "ingest_failures.jsonl"
                        failure_entry = {
                            "tar": str(tpath),
                            "member": m.name,
                            "error": f"{e.__class__.__name__}: {e}",
                            "ts": int(time.time()),
                        }
                        with open(failure_log, "a", encoding="utf-8") as ff:
                            ff.write(json.dumps(failure_entry) + "\n")
                    except Exception as log_err:
                        _eprint(f"[ingest] WARNING: could not log failure: {log_err}")

                    _eprint(f"[ingest] SKIP: {m.name} (use --strict-ingest to fail fast)")

                processed_count += 1
                # Both kinds belong to the same articles and SQLite transaction.
                if (
                    len(paper_ids_buf) >= paper_batch
                    or len(chunk_ids_buf) >= chunk_batch
                    or (not embed_producer and processed_count - persisted_count >= ckpt_every)
                ):
                    flush_tar_batch(processed_count)
                    persisted_count = processed_count
                    _render(force=True)

            if (
                pending_refreshes
                or processed_count != persisted_count
                or str(tpath) not in ckpt_stream
            ):
                flush_tar_batch(processed_count)
        _render(force=True)
        _progress_newline(sys.stderr)

    # Different shards can run in parallel. Two starts of the same shard must
    # serialize recovery, scanning, and publication against the same checkpoint.
    owner_lock = (
        producer_shard_lock(sqlite_dir, ckpt_shard_id, FileLock, database_open=True)
        if embed_producer and not _producer_locked
        else nullcontext()
    )
    with owner_lock, ExitStack() as readers:
        merged = None
        merged_has_file_hash = False
        merged_has_types = False
        merged_sequence = 0
        has_refresh_table = bool(
            conn.execute(
                "SELECT 1 FROM sqlite_master WHERE name='publication_refreshes'"
            ).fetchone()
        )
        merged_has_links = False
        ensure_in_index_columns(conn)
        ensure_paper_embedding_column(conn)
        paper_output_dir = (
            (paper_seg_writer.outdir if paper_seg_writer is not None else chunk_seg_writer.outdir)
            if embed_producer
            else paper_index_path.parent
        )
        publication = BatchPublication(
            conn,
            ckpt_path,
            ckpt_lock,
            ckpt_shard_id,
            paper_output_dir,
            chunk_seg_writer.outdir if embed_producer else chunk_index_path.parent,
        )
        if embed_producer:
            main_path = Path(os.environ.get("LITKIT_MERGED_DB", sqlite_dir / "litkit.sqlite3"))
            main_db = None
            shard_path = conn.execute("PRAGMA database_list").fetchone()[2]
            if main_path.is_file() and str(main_path.resolve()) != shard_path:
                main_db = readers.enter_context(readable_database(main_path))
                has_files = main_db.execute(
                    "SELECT 1 FROM sqlite_master WHERE type='table' AND name='files'"
                ).fetchone()
                if has_files and main_db.execute("SELECT 1 FROM files LIMIT 1").fetchone():
                    merged = main_db.cursor()
                    merged_has_file_hash = "content_sha256" in table_columns(main_db, "files")
                    merged_has_types = "publication_source" in table_columns(main_db, "papers")
                    merged_has_links = bool(
                        merged.execute(
                            "SELECT 1 FROM sqlite_master WHERE name='paper_citation_links'"
                        ).fetchone()
                    )
            producer_id = chunk_seg_writer.shard_id
            receipt = merged_checkpoints(main_db, producer_id).get(producer_id)
            merged_sequence = (receipt or {}).get("segment_sequence", 0)
            publication.bind_producer_outputs(receipt, main_db)
            verify_legacy_shard(
                conn,
                producer_id,
                paper_output_dir,
                chunk_seg_writer.outdir,
                merged_db=main_db,
            )
            # A legacy checkpoint can arrive without all of its shard rows.
            # After a merge the checkpoint can also outlive its database.
            # In both cases verify file records as the archives are replayed.
            journal = read_publication(conn)
            if (
                publication.checkpoint.get("build_stream")
                and not completed_checkpoint(conn)
                and not (journal and journal.tar is not None)
            ):
                publication.checkpoint.pop("build_stream")
                publication.save_checkpoint()
        if embed_producer or faiss_writer:
            with FileLock(faiss_lock) if faiss_writer else nullcontext():
                if publication.recover() and faiss_writer:
                    if paper_index is not None and paper_index_path.exists():
                        paper_index = faiss_load(paper_index_path)
                    chunk_index = faiss_load(chunk_index_path)
                elif faiss_writer and any(
                    getattr(index, "_litkit_failed_batch", False)
                    for index in supplied_indexes
                    if index is not None
                ):
                    raise ValueError(
                        "A failed batch modified these FAISS handles. "
                        "Reopen the saved indexes before retrying, or resume with the writer CLI."
                    )
        ckpt_stream = publication.checkpoint.setdefault("build_stream", {})
        # A rebuild is resumed without the destructive --rebuild flag. Keep
        # its revision policy for its unfinished archives, including later tars.
        if rebuild and tar_paths:
            publication.checkpoint["rebuild_tars"] = [str(path) for path in tar_paths]
            publication.save_checkpoint()
        rebuild_tars = publication.checkpoint.get("rebuild_tars", [])

        for tpath in tar_paths:
            process_tar(tpath)
            if str(tpath) in rebuild_tars:
                rebuild_tars.remove(str(tpath))
                if not rebuild_tars:
                    del publication.checkpoint["rebuild_tars"]
                publication.save_checkpoint()

    if not embed_producer:
        conn.execute("PRAGMA cache_spill=ON")

    # Return indices and counts (indices may have been wrapped)
    return paper_index, chunk_index, papers_added_total, chunks_added_total
