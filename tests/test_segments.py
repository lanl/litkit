"""Tests for litkit.segments: two-phase segment writers, the consumer's segment
ingestion, producer/consumer coordination, and build checkpoints, including the
producer's in process_tar_files."""

import json
import os
import sqlite3
from functools import partial
from types import SimpleNamespace

import faiss
import numpy as np
import pytest

import litkit.build.ingest_loop as ingest_loop
import litkit.index.io as index_io
import litkit.segments.ingest as ingest_mod
from conftest import CORPUS, FakeEmbedder, jats, write_tar
from litkit.build.consume import run_consume_only_mode
from litkit.build.ingest_loop import process_tar_files
from litkit.concurrent.locking import FileLock
from litkit.db import init_db, init_shard_db, shard_db_path
from litkit.index import faiss_load, faiss_save_force, flat_ip_index, hnsw_index, kind_and_core
from litkit.segments.checkpoint import (
    clear_shard_checkpoints,
    load_checkpoint,
    save_checkpoint,
    shard_ckpt_path,
)
from litkit.segments.coordination import ConsumerCoordinator, ProducerCoordinator
from litkit.segments.ingest import _glob_segment_files, ingest_chunk_segments, ingest_paper_segments
from litkit.segments.metadata import has_segment_files
from litkit.segments.writer import (
    ChunkSegmentWriter,
    SegmentWriter,
    cleanup_orphan_pending_files,
)


def _names(d):
    return sorted(p.name for p in d.iterdir())


@pytest.fixture
def seg_dir(tmp_path):
    d = tmp_path / "emb_segments"
    d.mkdir()
    return d


# --------------------------------------------------------------------- writers


def test_paper_segment_round_trip(seg_dir, unit_vectors):
    X = unit_vectors(3, 8)
    w = SegmentWriter(seg_dir, dtype="fp32", shard_id=12)
    pending = w.write(doc_ids=["tar://a!/1", "tar://a!/2", "tar://a!/3"], vecs=X)
    assert pending.name.startswith("paper_seg_12_0_")
    assert pending.name.endswith("_pending.npz")
    assert w.finalize() == 1
    (final,) = seg_dir.glob("paper_seg_12_0_*.npz")
    assert not final.name.endswith("_pending.npz")
    with np.load(final, allow_pickle=True) as z:
        assert list(z["doc_ids"]) == ["tar://a!/1", "tar://a!/2", "tar://a!/3"]
        assert str(z["kind"]) == "papers"
        np.testing.assert_array_equal(z["vecs"], X)  # fp32 stores the exact bits


def test_chunk_segment_round_trip_fp16(seg_dir, unit_vectors):
    X = unit_vectors(3, 8)
    w = ChunkSegmentWriter(seg_dir, dtype="fp16", shard_id=0)
    w.write(paper_doc_ids=["d1", "d1", "d2"], ords=[-1, 0, 0], vecs=X)
    w.finalize()
    (final,) = seg_dir.glob("chunk_seg_0_0_*.npz")
    with np.load(final, allow_pickle=True) as z:
        assert list(z["paper_doc_ids"]) == ["d1", "d1", "d2"]
        assert z["ords"].tolist() == [-1, 0, 0]
        assert z["vecs"].dtype == np.float16
        # fp16 has an 11-bit significand: relative error <= 2**-11 ~ 4.9e-4.
        np.testing.assert_allclose(z["vecs"].astype(np.float32), X, rtol=5e-4, atol=1e-7)


def test_add_flushes_every_segment_size(seg_dir):
    w = SegmentWriter(seg_dir, segment_size=3, dtype="fp32")
    for i in range(7):
        w.add(f"d{i}", np.ones((1, 4), dtype=np.float32))
    assert w.pending_count == 2  # 7 adds with size 3: two full segments, 1 buffered
    w.close()  # flushes the last one but does not finalize
    assert w.pending_count == 3
    assert w.finalize() == 3
    counts = []
    for p in sorted(seg_dir.glob("paper_seg_*.npz")):
        with np.load(p, allow_pickle=True) as z:
            counts.append(len(z["doc_ids"]))
    assert sorted(counts) == [1, 3, 3]


def test_empty_write_writes_nothing(seg_dir):
    w = ChunkSegmentWriter(seg_dir)
    assert w.write(paper_doc_ids=[], ords=[], vecs=np.zeros((0, 4))) is None
    assert w.flush() is None
    assert _names(seg_dir) == []


def test_cleanup_pending_removes_only_this_writers_files(seg_dir, unit_vectors):
    papers = SegmentWriter(seg_dir, dtype="fp32")
    chunks = ChunkSegmentWriter(seg_dir, dtype="fp32")
    papers.write(doc_ids=["d"], vecs=unit_vectors(1, 4))
    papers.finalize()
    chunks.write(paper_doc_ids=["d"], ords=[0], vecs=unit_vectors(1, 4))
    assert chunks.cleanup_pending() == 1
    assert chunks.pending_count == 0
    assert [n.startswith("paper_seg_") for n in _names(seg_dir)] == [True]


def test_cleanup_orphan_pending_files(seg_dir, unit_vectors):
    w = ChunkSegmentWriter(seg_dir, dtype="fp32")
    w.write(paper_doc_ids=["d"], ords=[0], vecs=unit_vectors(1, 4))
    w.write(paper_doc_ids=["e"], ords=[0], vecs=unit_vectors(1, 4))
    w.finalize()
    w.write(paper_doc_ids=["f"], ords=[0], vecs=unit_vectors(1, 4))  # left pending
    assert cleanup_orphan_pending_files(seg_dir) == 1
    assert len(list(seg_dir.glob("chunk_seg_*.npz"))) == 2
    assert cleanup_orphan_pending_files(seg_dir / "missing") == 0


def _write_one(kind, seg_dir, vec):
    if kind == "papers":
        w = SegmentWriter(seg_dir, dtype="fp32")
        w.write(doc_ids=["d"], vecs=vec)
    else:
        w = ChunkSegmentWriter(seg_dir, dtype="fp32")
        w.write(paper_doc_ids=["d"], ords=[0], vecs=vec)
    return w


@pytest.mark.parametrize("kind", ["papers", "chunks"])
def test_consumer_does_not_see_pending_segments(seg_dir, unit_vectors, kind):
    _write_one(kind, seg_dir, unit_vectors(1, 4))  # pending, not finalized
    assert _glob_segment_files(seg_dir, kind) == []
    assert has_segment_files(seg_dir) is False


@pytest.mark.parametrize("kind", ["papers", "chunks"])
def test_consumer_sees_finalized_segments(seg_dir, unit_vectors, kind):
    """Control for the #4 test above."""
    _write_one(kind, seg_dir, unit_vectors(1, 4)).finalize()
    assert len(_glob_segment_files(seg_dir, kind)) == 1
    assert has_segment_files(seg_dir) is True


# -------------------------------------------------------------- consumer ingest

DIM = 16
N_PAPERS = 8
PER_SEGMENT = 2
SEGMENT_PREFIX = {"papers": "paper_seg_", "chunks": "chunk_seg_"}


class Killed(BaseException):
    """The job is killed here (SLURM time limit, or SIGTERM and os._exit): none of
    litkit's except clauses run."""


@pytest.fixture
def consumer(tmp_path, seg_dir, unit_vectors):
    """A merged main database of N_PAPERS papers with one chunk each, their finalized
    paper and chunk segments (PER_SEGMENT papers per file), and the consumer's paths."""
    sqlite_dir = tmp_path / "sqlite"
    conn = init_db(sqlite_dir / "litkit.sqlite3")
    doc_ids = [f"tar:///corpus/a.tar!/{i}.nxml" for i in range(N_PAPERS)]
    for doc_id in doc_ids:
        pid = conn.execute("INSERT INTO papers(doc_id) VALUES (?)", (doc_id,)).lastrowid
        conn.execute("INSERT INTO chunks(paper_id, ord, text) VALUES (?, 0, 'text')", (pid,))
    conn.commit()
    for start in range(0, N_PAPERS, PER_SEGMENT):
        batch = doc_ids[start : start + PER_SEGMENT]
        papers = SegmentWriter(seg_dir, dtype="fp32")
        papers.write(doc_ids=batch, vecs=unit_vectors(len(batch), DIM))
        papers.finalize()
        chunks = ChunkSegmentWriter(seg_dir, dtype="fp32")
        chunks.write(paper_doc_ids=batch, ords=[0] * len(batch), vecs=unit_vectors(len(batch), DIM))
        chunks.finalize()
    (tmp_path / "indices").mkdir()
    faiss_lock, db_lock = sqlite_dir / "faiss.writer.lock", sqlite_dir / "db.writer.lock"
    yield SimpleNamespace(
        conn=conn,
        seg_dir=seg_dir,
        doc_ids=doc_ids,
        index_path={kind: tmp_path / "indices" / f"{kind}.faiss" for kind in SEGMENT_PREFIX},
        ids={
            kind: [r[0] for r in conn.execute(f"SELECT id FROM {kind} ORDER BY id")]
            for kind in SEGMENT_PREFIX
        },
        faiss_lock=faiss_lock,
        db_lock=db_lock,
        FileLock=partial(FileLock, db_lock_path=db_lock, faiss_lock_path=faiss_lock),
    )
    conn.close()


def _empty_index(kind):
    # HNSW, the default paper index, can't remove vectors.
    return faiss.IndexIDMap2(hnsw_index(DIM, M=16) if kind == "papers" else flat_ip_index(DIM))


def _ingest(c, kind, index):
    ingest = ingest_paper_segments if kind == "papers" else ingest_chunk_segments
    index, _ = ingest(
        c.conn, index, c.seg_dir, c.faiss_lock, c.index_path[kind], c.db_lock, FileLock=c.FileLock
    )
    return index


def _rerun(c, kind):
    """Rerun the consumer on the saved index; return the index it leaves on disk."""
    _ingest(c, kind, faiss_load(c.index_path[kind]))
    return faiss_load(c.index_path[kind])


def _saved_ids(index):
    return sorted(faiss.vector_to_array(index.id_map).tolist())


def _segment_files(seg_dir, kind):
    return [n for n in _names(seg_dir) if n.startswith(SEGMENT_PREFIX[kind])]


@pytest.mark.parametrize("kind", ["papers", "chunks"])
def test_segments_are_kept_until_a_save_covers_them(consumer, monkeypatch, kind):
    """#2: saves are throttled, so a job killed before its final save must leave the
    segments consumed since the last save on disk, for the rerun to add."""
    c = consumer
    monkeypatch.setattr(index_io, "_SAVE_MIN_SEC", 3600)  # only the first, forced, save runs
    save_force = ingest_mod.faiss_save_force
    forced = []

    def kill_at_second_forced_save(index, path):
        if forced:
            raise Killed
        forced.append(path)
        return save_force(index, path)

    monkeypatch.setattr(ingest_mod, "faiss_save_force", kill_at_second_forced_save)
    try:
        _ingest(c, kind, _empty_index(kind))
    except Killed:
        pass  # killed at its final save, or right after it returns without one
    monkeypatch.setattr(ingest_mod, "faiss_save_force", save_force)
    assert faiss_load(c.index_path[kind]).ntotal == PER_SEGMENT  # the first segment's save

    assert _saved_ids(_rerun(c, kind)) == c.ids[kind]
    assert _segment_files(c.seg_dir, kind) == []


def test_rerun_after_kill_between_save_and_delete_adds_no_duplicate(consumer, monkeypatch):
    """#2: a job killed after a save covered a segment, but before the segment was deleted,
    leaves it claimed (.ingesting). The rerun must not add its vectors again, since the
    HNSW paper index can't remove them."""
    c = consumer
    remove = os.remove

    def kill_at_first_segment_delete(path):
        if str(path).endswith(".ingesting"):
            raise Killed
        remove(path)

    monkeypatch.setattr(os, "remove", kill_at_first_segment_delete)
    with pytest.raises(Killed):
        _ingest(c, "papers", _empty_index("papers"))
    monkeypatch.setattr(os, "remove", remove)
    assert faiss_load(c.index_path["papers"]).ntotal == PER_SEGMENT
    assert sum(n.endswith(".ingesting") for n in _names(c.seg_dir)) == 1

    saved = _rerun(c, "papers")
    assert kind_and_core(saved)[0] == "hnsw"
    assert saved.ntotal == N_PAPERS
    assert _saved_ids(saved) == c.ids["papers"]
    assert _segment_files(c.seg_dir, "papers") == []


def test_claimed_segment_replaces_vectors_in_an_index_that_can_remove_them(consumer, unit_vectors):
    """Only HNSW skips the IDs it holds when a claimed (.ingesting) file is retried. A
    flat index replaces their vectors, as for any other segment."""
    c = consumer
    index = _ingest(c, "chunks", _empty_index("chunks"))
    assert _segment_files(c.seg_dir, "chunks") == []
    writer = ChunkSegmentWriter(c.seg_dir, dtype="fp32")
    pending = writer.write(paper_doc_ids=c.doc_ids[:2], ords=[0, 0], vecs=unit_vectors(2, DIM))
    writer.finalize()
    final = pending.with_name(pending.name.replace("_pending.npz", ".npz"))
    os.replace(final, final.with_name(final.name + ".ingesting"))  # claimed, then stopped
    with np.load(final.with_name(final.name + ".ingesting")) as z:
        new = z["vecs"]

    index = _ingest(c, "chunks", index)
    assert index.ntotal == N_PAPERS
    replaced = np.vstack([index.reconstruct(i) for i in c.ids["chunks"][:2]])
    np.testing.assert_allclose(replaced, new, rtol=1e-6, atol=1e-6)


# ---------------------------------------------------------------- coordination


def test_consume_only_removes_producer_markers_once_it_succeeds(consumer):
    """#5: markers left after a consume made the next multi-node job's consumer start at
    once, before its producers had finished, and blocked --rebuild."""
    c = consumer
    with c.FileLock(c.faiss_lock):
        for kind in SEGMENT_PREFIX:
            faiss_save_force(_empty_index(kind), c.index_path[kind])
    consume = partial(
        run_consume_only_mode,
        c.conn,
        seg_dir=c.seg_dir,
        num_shards=2,
        paper_index_path=c.index_path["papers"],
        chunk_index_path=c.index_path["chunks"],
        faiss_lock_path=c.faiss_lock,
        db_lock_path=c.db_lock,
        FileLock=c.FileLock,
        poll_interval=0,
        timeout=0,
    )
    ProducerCoordinator(c.seg_dir, 0, 2).mark_complete()
    assert consume() is False  # producer 1 isn't done: nothing consumed, marker kept
    assert ConsumerCoordinator(c.seg_dir, 2).completed_shards() == [0]

    ProducerCoordinator(c.seg_dir, 1, 2).mark_complete()
    assert consume() is True
    assert faiss_load(c.index_path["papers"]).ntotal == N_PAPERS
    assert faiss_load(c.index_path["chunks"]).ntotal == N_PAPERS
    assert _names(c.seg_dir) == []  # every segment and marker removed


# ------------------------------------------------------------------ checkpoints


@pytest.fixture
def sqlite_dir(tmp_path):
    d = tmp_path / "sqlite"
    d.mkdir()
    return d


def test_checkpoint_round_trip_leaves_no_temp_file(sqlite_dir):
    ckpt = sqlite_dir / "build_checkpoint.json"
    data = {"build_stream": {"/path/to/a.tar": 1200, "/path/to/b.tar": 7}}
    save_checkpoint(data, ckpt, sqlite_dir / "ckpt.writer.lock")
    assert load_checkpoint(ckpt) == data
    assert json.loads(ckpt.read_text()) == data
    assert not list(sqlite_dir.glob("*.tmp"))


def test_checkpoint_save_replaces_previous(sqlite_dir):
    ckpt = sqlite_dir / "build_checkpoint.json"
    lock = sqlite_dir / "ckpt.writer.lock"
    save_checkpoint({"n": 1}, ckpt, lock)
    save_checkpoint({"n": 2}, ckpt, lock)
    assert load_checkpoint(ckpt) == {"n": 2}


def test_shard_checkpoints_are_separate_files(sqlite_dir):
    ckpt = sqlite_dir / "build_checkpoint.json"
    lock = sqlite_dir / "ckpt.writer.lock"
    save_checkpoint({"who": "shared"}, ckpt, lock)
    save_checkpoint({"who": 3}, ckpt, lock, shard_id=3)
    save_checkpoint({"who": 12}, ckpt, lock, shard_id=12)
    assert load_checkpoint(ckpt) == {"who": "shared"}
    assert load_checkpoint(ckpt, shard_id=3) == {"who": 3}
    assert load_checkpoint(ckpt, shard_id=12) == {"who": 12}
    assert load_checkpoint(ckpt, shard_id=4) == {}
    assert shard_ckpt_path(sqlite_dir, 3).name == "build_checkpoint_shard_03.json"
    assert shard_ckpt_path(sqlite_dir, 12).name == "build_checkpoint_shard_12.json"


def test_missing_or_corrupt_checkpoint_loads_empty(sqlite_dir):
    """A corrupt checkpoint restarts the scan from the beginning rather than crashing.

    That is safe only because already-ingested members are skipped through the
    files table; this pins the current behavior.
    """
    ckpt = sqlite_dir / "build_checkpoint.json"
    assert load_checkpoint(ckpt) == {}
    ckpt.write_text('{"build_stream": {"a": 1')  # truncated write
    assert load_checkpoint(ckpt) == {}


def test_clear_shard_checkpoints_removes_stale_higher_shards(sqlite_dir):
    for i in (0, 1, 2, 7, 15):
        shard_ckpt_path(sqlite_dir, i).write_text("{}")
    shared = sqlite_dir / "build_checkpoint.json"
    shared.write_text("{}")
    # The previous build had 3 shards, but files from an older 16-shard build remain.
    assert clear_shard_checkpoints(sqlite_dir, num_shards=3) == 5
    assert _names(sqlite_dir) == ["build_checkpoint.json"]


# -------------------------------------------------------- producer checkpoint


class OutOfMemoryOnce(FakeEmbedder):
    """Fails its first batch, as a CUDA out-of-memory error would."""

    def __init__(self):
        super().__init__(DIM)
        self.failed = False

    def encode(self, texts, **kwargs):
        if not self.failed:
            self.failed = True
            raise RuntimeError("CUDA out of memory")
        return super().encode(texts, **kwargs)


def _build(
    tmp_path, tar, conn, paper_embedder, chunk_embedder, *, writer=False, rebuild=False, strict=True
):
    """Run one build over one tar, flushing papers every 2 articles. Chunks are flushed only
    at the tar boundary by the producer (shard 0, writing segments), and only after the tar
    loop by the writer, which adds to the indices it saved before, if any, as a restart
    does. The producer is asked to checkpoint after every article, which it must not do
    before the tar boundary (#3); the writer isn't asked to checkpoint before the tar
    boundary, so it commits only at its flushes and there."""
    sqlite_dir = tmp_path / "sqlite"
    seg_dir = tmp_path / "emb_segments"
    indices = tmp_path / "indices"
    indices.mkdir(exist_ok=True)
    faiss_lock, db_lock = sqlite_dir / "faiss.writer.lock", sqlite_dir / "db.writer.lock"
    return process_tar_files(
        tar_paths=[tar],
        conn=conn,
        paper_embedder=paper_embedder,
        chunk_embedder=chunk_embedder,
        paper_index=_saved_or_empty(indices / "papers.faiss", "papers") if writer else None,
        chunk_index=_saved_or_empty(indices / "chunks.faiss", "chunks") if writer else None,
        paper_seg_writer=None if writer else SegmentWriter(seg_dir, dtype="fp32"),
        chunk_seg_writer=None if writer else ChunkSegmentWriter(seg_dir, dtype="fp32"),
        ckpt_path=sqlite_dir / "build_checkpoint.json",
        ckpt_lock=sqlite_dir / "ckpt.writer.lock",
        faiss_lock=faiss_lock,
        db_lock=db_lock,
        paper_index_path=indices / "papers.faiss",
        chunk_index_path=indices / "chunks.faiss",
        sqlite_dir=sqlite_dir,
        FileLock=partial(FileLock, db_lock_path=db_lock, faiss_lock_path=faiss_lock),
        rebuild=rebuild,
        embed_producer=not writer,
        faiss_writer=writer,
        strict_ingest=strict,
        paper_batch=2,
        chunk_batch=10_000,
        ckpt_every=1000 if writer else 1,
        paper_embed_bs=8,
        chunk_embed_bs=8,
        chunk_target_chars=1200,
        chunk_min_chars=0,
        chunk_overlap=0,
        ckpt_shard_id=None if writer else 0,
        parse_workers=1,
    )


def _saved_or_empty(path, kind):
    return faiss_load(path) if path.exists() else _empty_index(kind)


def _corpus_tar(tmp_path):
    return write_tar(tmp_path / "a.tar", {f"{v['pmcid']}.nxml": jats(**v) for v in CORPUS.values()})


def _open_db(tmp_path, *, writer):
    sqlite_dir = tmp_path / "sqlite"
    if writer:
        return init_db(sqlite_dir / "litkit.sqlite3")
    return init_shard_db(shard_db_path(sqlite_dir, 0), 0)


def _row_counts(conn):
    tables = ("papers", "chunks", "files")
    return {t: conn.execute(f"SELECT count(*) FROM {t}").fetchone()[0] for t in tables}


@pytest.mark.parametrize("rebuild", [True, False], ids=["rebuild", "update"])
def test_producer_checkpoint_counts_no_article_whose_segment_is_deleted(tmp_path, seg_dir, rebuild):
    """#3: a mid-tar flush leaves its segment pending until the tar boundary, and
    cleanup_pending() deletes it if the tar-boundary flush fails. A checkpoint that
    counted those articles made the restart skip them: no vectors, ever.

    #13: so did the files table, on a restart without --rebuild, when each article was
    committed on its own. The producer commits only at the tar boundary, before finalize(),
    so the failed flush rolls back every article whose segment cleanup_pending() deletes."""
    tar = _corpus_tar(tmp_path)
    doc_ids = {f"tar://{tar}!/{v['pmcid']}.nxml" for v in CORPUS.values()}
    ckpt = tmp_path / "sqlite" / "build_checkpoint.json"
    conn = _open_db(tmp_path, writer=False)
    try:
        papers = FakeEmbedder(DIM)
        with pytest.raises(RuntimeError, match="out of memory"):
            _build(tmp_path, tar, conn, papers, OutOfMemoryOnce())
        assert [len(batch) for batch in papers.calls] == [2, 1]  # one mid-tar flush
        assert _names(seg_dir) == []  # cleanup_pending() deleted the mid-tar segment too
        assert load_checkpoint(ckpt, shard_id=0).get("build_stream", {}).get(str(tar), 0) == 0
        assert _row_counts(conn) == {"papers": 0, "chunks": 0, "files": 0}

        _build(tmp_path, tar, conn, FakeEmbedder(DIM), FakeEmbedder(DIM), rebuild=rebuild)
    finally:
        conn.close()
    for kind, key in (("paper", "doc_ids"), ("chunk", "paper_doc_ids")):
        produced = set()
        for path in seg_dir.glob(f"{kind}_seg_*.npz"):
            with np.load(path, allow_pickle=True) as z:
                produced.update(str(d) for d in z[key])
        assert produced == doc_ids, kind
    assert load_checkpoint(ckpt, shard_id=0)["build_stream"][str(tar)] == len(CORPUS)


def test_writer_restart_indexes_every_article_after_a_failed_flush(tmp_path, monkeypatch):
    """#13: a failed embedding rolls back every row since the last commit. When each
    article was committed on its own, the rows stayed at in_index=0 with no vectors, and a
    restart without --rebuild skipped them through the files table, leaving them to the
    backfill the CLI runs after the tar loop."""
    monkeypatch.setattr(index_io, "_SAVE_MIN_SEC", 0)  # no throttle: each flush marks its rows
    tar = _corpus_tar(tmp_path)
    conn = _open_db(tmp_path, writer=True)
    try:
        with pytest.raises(RuntimeError, match="out of memory"):
            _build(tmp_path, tar, conn, OutOfMemoryOnce(), FakeEmbedder(DIM), writer=True)
        assert _row_counts(conn) == {"papers": 0, "chunks": 0, "files": 0}

        _build(tmp_path, tar, conn, FakeEmbedder(DIM), FakeEmbedder(DIM), writer=True)
        assert _row_counts(conn)["papers"] == len(CORPUS)
        for table in ("papers", "chunks"):
            rows = conn.execute(f"SELECT id, in_index FROM {table} ORDER BY id").fetchall()
            assert {in_index for _, in_index in rows} == {1}, table
            saved = faiss_load(tmp_path / "indices" / f"{table}.faiss")
            assert _saved_ids(saved) == [i for i, _ in rows], table
    finally:
        conn.close()


def test_writer_restart_after_a_failure_past_the_save_adds_no_second_vector(tmp_path, monkeypatch):
    """#13: a writer commits a batch's rows once they are embedded, before a save can write
    their vectors. Rolled back after the save, by an error or SIGTERM before the commit,
    the rows would come back on the restart under the same ids, and the HNSW paper index,
    which can't remove vectors, would hold two of each."""
    monkeypatch.setattr(index_io, "_SAVE_MIN_SEC", 0)  # no throttle
    flush_marks = ingest_loop.db_flush_pending_marks
    failed = []

    def fail_after_the_first_save(cur):
        if not failed:
            failed.append(True)
            raise RuntimeError("killed after the save")
        return flush_marks(cur)

    monkeypatch.setattr(ingest_loop, "db_flush_pending_marks", fail_after_the_first_save)
    tar = _corpus_tar(tmp_path)
    conn = _open_db(tmp_path, writer=True)
    try:
        with pytest.raises(RuntimeError, match="after the save"):
            _build(tmp_path, tar, conn, FakeEmbedder(DIM), FakeEmbedder(DIM), writer=True)
        assert _saved_ids(faiss_load(tmp_path / "indices" / "papers.faiss")) == [1, 2]

        _build(tmp_path, tar, conn, FakeEmbedder(DIM), FakeEmbedder(DIM), writer=True)
        ids = [r[0] for r in conn.execute("SELECT id FROM papers ORDER BY id")]
    finally:
        conn.close()
    assert ids == [1, 2, 3]
    assert _saved_ids(faiss_load(tmp_path / "indices" / "papers.faiss")) == ids


class Peeking(FakeEmbedder):
    """Records, at each call, how many papers a second connection to the database sees."""

    def __init__(self, db_path):
        super().__init__(DIM)
        self.db_path = db_path
        self.seen = []

    def encode(self, texts, **kwargs):
        other = sqlite3.connect(self.db_path, timeout=0)  # a locked database fails the test
        try:
            self.seen.append(other.execute("SELECT count(*) FROM papers").fetchone()[0])
        finally:
            other.close()
        return super().encode(texts, **kwargs)


@pytest.mark.parametrize(
    "writer, seen",
    [
        # Papers mid-tar after articles 2, 4 and 6, then the 7th paper and all the chunks
        # at the tar boundary: all before the tar boundary's commit.
        (False, [0, 0, 0, 0, 0]),
        # Papers after articles 2, 4 and 6, each flush committing its batch once it is
        # embedded, then the 7th paper and all the chunks after the tar boundary's commit.
        # Only the first save runs (it is forced): the commits don't wait for a save.
        (True, [0, 2, 4, 7, 7]),
    ],
    ids=["producer", "writer"],
)
def test_other_connections_see_no_article_before_its_batch_commits(
    tmp_path, monkeypatch, writer, seen
):
    """#13: each article's SAVEPOINT was the outermost transaction, so its RELEASE
    committed it; the articles of a batch now share one transaction. Searches still read
    the database while the writer embeds a batch: its page cache is tiny here, so the batch
    outgrows it, as a large batch outgrows the default 2 MB, and must not spill to the file
    and lock them out. Producers may spill: no one else reads their shard databases."""
    monkeypatch.setattr(ingest_loop, "faiss_save", lambda index, path: False)  # throttled
    tar = write_tar(
        tmp_path / "a.tar",
        {
            f"PMC2000{i}.nxml": jats(
                pmcid=f"PMC2000{i}",
                title=f"Article {i}",
                abstract=f"Abstract of article {i}.",
                paragraphs=[f"Body of article {i}."],
            )
            for i in range(7)
        },
    )
    conn = _open_db(tmp_path, writer=writer)
    if writer:
        conn.execute("PRAGMA cache_size=10")  # pages
    db_path = conn.execute("PRAGMA database_list").fetchone()[2]
    papers, chunks = Peeking(db_path), Peeking(db_path)
    try:
        _build(tmp_path, tar, conn, papers, chunks, writer=writer)
    finally:
        conn.close()
    assert papers.seen + chunks.seen == seen


def test_error_that_ends_the_batch_transaction_stops_the_build(tmp_path, monkeypatch):
    """After some errors (disk full, I/O error) SQLite rolls back the whole transaction,
    which now holds every article since the last commit. Those are still in the embedding
    buffers, so the build stops instead of skipping the article, as it does for other
    errors without --strict-ingest; a restart redoes them."""
    tar = _corpus_tar(tmp_path)
    conn = _open_db(tmp_path, writer=True)
    register_file = ingest_loop.db_register_file

    def disk_full_at_second_article(cur, path, paper_id, st):
        if path.endswith(f"{CORPUS['egfr']['pmcid']}.nxml"):
            cur.execute("ROLLBACK")  # what SQLite does on SQLITE_FULL
            raise sqlite3.OperationalError("database or disk is full")
        return register_file(cur, path, paper_id, st)

    monkeypatch.setattr(ingest_loop, "db_register_file", disk_full_at_second_article)
    try:
        with pytest.raises(sqlite3.OperationalError, match="disk is full"):
            embedders = FakeEmbedder(DIM), FakeEmbedder(DIM)
            _build(tmp_path, tar, conn, *embedders, writer=True, strict=False)
        assert _row_counts(conn) == {"papers": 0, "chunks": 0, "files": 0}
    finally:
        conn.close()
