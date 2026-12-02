"""Tests for litkit.segments: two-phase segment writers, the consumer's segment
ingestion, producer/consumer coordination, and build checkpoints, including the
producer's in process_tar_files."""

import json
import os
from functools import partial
from types import SimpleNamespace

import faiss
import numpy as np
import pytest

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


@pytest.mark.parametrize("kind", ["papers", "chunks"])
def test_consumer_reads_double_digit_writer_counters_in_order(seg_dir, kind):
    w = SegmentWriter(seg_dir, dtype="fp32") if kind == "papers" else ChunkSegmentWriter(seg_dir, dtype="fp32")
    keys = {"doc_ids": ["d"]} if kind == "papers" else {"paper_doc_ids": ["d"], "ords": [0]}
    for revision in range(12):
        w.write(**keys, vecs=np.array([[revision]], dtype=np.float32))
    assert w.finalize() == 12
    revisions = []
    for path in _glob_segment_files(seg_dir, kind):
        with np.load(path) as segment:
            revisions.append(segment["vecs"].item())
    assert revisions == list(range(12))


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


@pytest.mark.parametrize("kind", ["papers", "chunks"])
def test_segment_writer_keeps_failed_rename_for_retry(seg_dir, unit_vectors, monkeypatch, kind):
    from pathlib import Path

    writer = _write_one(kind, seg_dir, unit_vectors(1, 4))
    with monkeypatch.context() as fault:

        def fail_replace(*args):
            raise OSError("rename failed")

        fault.setattr(Path, "replace", fail_replace)
        with pytest.raises(OSError, match="rename failed"):
            writer.finalize()
    assert writer.pending_count == 1
    assert not has_segment_files(seg_dir)
    assert writer.finalize() == 1


@pytest.mark.parametrize("kind", ["papers", "chunks"])
def test_segment_writer_rejects_incomplete_embedding_batch(seg_dir, unit_vectors, kind):
    if kind == "papers":
        writer = SegmentWriter(seg_dir)
        keys = dict(doc_ids=["a", "b"])
    else:
        writer = ChunkSegmentWriter(seg_dir)
        keys = dict(paper_doc_ids=["a", "b"], ords=[0, 1])
    with pytest.raises(ValueError, match="same length"):
        writer.write(**keys, vecs=unit_vectors(1, 4))
    assert writer.flush() is None
    assert list(seg_dir.iterdir()) == []


@pytest.mark.parametrize("kind", ["papers", "chunks"])
def test_retry_after_disk_error_keeps_buffered_vectors_once(seg_dir, unit_vectors, monkeypatch, kind):
    vectors = unit_vectors(2, 4)
    if kind == "papers":
        writer = SegmentWriter(seg_dir, segment_size=2)
        writer.add("first", vectors[0])
        args = ("second", vectors[1])
        key = "doc_ids"
    else:
        writer = ChunkSegmentWriter(seg_dir, segment_size=2)
        writer.add("first", 0, vectors[0])
        args = ("second", 1, vectors[1])
        key = "paper_doc_ids"

    def full_disk(*args, **kwargs):
        raise OSError("disk full")

    with monkeypatch.context() as fault:
        fault.setattr(np, "savez_compressed", full_disk)
        with pytest.raises(OSError, match="disk full"):
            writer.add(*args)
    assert list(seg_dir.iterdir()) == []
    writer.add(*args)
    assert writer.finalize() == 1
    with np.load(next(seg_dir.iterdir()), allow_pickle=True) as segment:
        assert segment[key].tolist() == ["first", "second"]
        np.testing.assert_array_equal(segment["vecs"], vectors.astype("float16"))


@pytest.mark.parametrize("kind", ["papers", "chunks"])
def test_retry_finishes_other_segments_after_successful_rename_raises(seg_dir, unit_vectors, monkeypatch, kind):
    from pathlib import Path

    vectors = unit_vectors(2, 4)
    w = _write_one(kind, seg_dir, vectors[:1])
    if kind == "papers":
        w.write(doc_ids=["d"], vecs=vectors[1:])
    else:
        w.write(paper_doc_ids=["d"], ords=[0], vecs=vectors[1:])
    replace = Path.replace
    with monkeypatch.context() as fault:
        def exit_after_rename(path, target):
            replace(path, target)
            raise KeyboardInterrupt
        fault.setattr(Path, "replace", exit_after_rename)
        with pytest.raises(KeyboardInterrupt):
            w.finalize()
    [first] = _glob_segment_files(seg_dir, kind)
    with np.load(first) as segment:
        np.testing.assert_array_equal(segment["vecs"], vectors[:1])
    first.unlink()  # A consumer can finish the first segment before retry.
    assert w.finalize() == 1
    [second] = _glob_segment_files(seg_dir, kind)
    with np.load(second) as segment:
        np.testing.assert_array_equal(segment["vecs"], vectors[1:])


def test_cluster_segment_commands_use_consumer_discovery(seg_dir):
    import subprocess
    import sys
    from litkit.segments import discovery

    def run(command):
        return subprocess.check_output(
            [sys.executable, "-I", discovery.__file__, command, str(seg_dir)], text=True
        ).strip()

    stage = seg_dir / ".litkit-batch-hidden"
    stage.mkdir()
    (stage / "paper_seg_0_0_x.npz").touch()
    (seg_dir / "paper_seg_0_0_x_pending.npz").touch()
    (seg_dir / "unrelated.npz").touch()
    assert run("count") == "0"
    claim = seg_dir / "chunk_seg_3_0_x.npz.ingesting"
    claim.touch()
    assert run("count") == "1"
    assert run("sample") == str(claim)
    assert run("shards") == "4"
    (seg_dir / "build_meta.json").write_text('{"num_shards": 8}')
    assert run("shards") == "8"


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
    prefix = "paper_seg" if kind == "papers" else "chunk_seg"
    for suffix in (".npz.pending", ".npz.pending.npz", ".npz.pending.npz.ingesting"):
        (seg_dir / f"{prefix}_0_0_legacy{suffix}").touch()
    assert _glob_segment_files(seg_dir, kind) == []
    assert has_segment_files(seg_dir) is False


@pytest.mark.parametrize("kind", ["papers", "chunks"])
def test_consumer_sees_finalized_segments(seg_dir, unit_vectors, kind):
    """Control for the #4 test above."""
    _write_one(kind, seg_dir, unit_vectors(1, 4)).finalize()
    assert len(_glob_segment_files(seg_dir, kind)) == 1
    assert has_segment_files(seg_dir) is True


@pytest.mark.parametrize("kind,prefix", [("papers", "papers.seg."), ("chunks", "chunks_")])
def test_legacy_segments_and_interrupted_claims_remain_discoverable(seg_dir, kind, prefix):
    ready = seg_dir / f"{prefix}old.npz.ingesting"
    pending = seg_dir / f"{prefix}new_pending.npz.ingesting"
    pending.touch()
    assert not has_segment_files(seg_dir)
    ready.touch()
    assert _glob_segment_files(seg_dir, kind) == [ready]
    assert has_segment_files(seg_dir)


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
    """Fail the final chunk embedding after one completed batch."""

    def __init__(self):
        super().__init__(DIM)
        self.failed = False

    def encode(self, texts, **kwargs):
        if self.calls and not self.failed:
            self.failed = True
            raise RuntimeError("CUDA out of memory")
        return super().encode(texts, **kwargs)


def _produce(tmp_path, tar, conn, paper_embedder, chunk_embedder, *, rebuild=False):
    """Run producer shard 0 with unequal paper and chunk batch thresholds."""
    sqlite_dir = tmp_path / "sqlite"
    seg_dir = tmp_path / "emb_segments"
    return process_tar_files(
        tar_paths=[tar],
        conn=conn,
        paper_embedder=paper_embedder,
        chunk_embedder=chunk_embedder,
        paper_index=None,
        chunk_index=None,
        paper_seg_writer=SegmentWriter(seg_dir, dtype="fp32"),
        chunk_seg_writer=ChunkSegmentWriter(seg_dir, dtype="fp32"),
        ckpt_path=sqlite_dir / "build_checkpoint.json",
        ckpt_lock=sqlite_dir / "ckpt.writer.lock",
        faiss_lock=sqlite_dir / "faiss.writer.lock",
        db_lock=sqlite_dir / "db.writer.lock",
        paper_index_path=tmp_path / "indices" / "papers.faiss",
        chunk_index_path=tmp_path / "indices" / "chunks.faiss",
        sqlite_dir=sqlite_dir,
        FileLock=FileLock,
        rebuild=rebuild,
        embed_producer=True,
        faiss_writer=False,
        strict_ingest=True,
        paper_batch=2,
        chunk_batch=10_000,
        ckpt_every=1,
        paper_embed_bs=8,
        chunk_embed_bs=8,
        chunk_target_chars=1200,
        chunk_min_chars=0,
        chunk_overlap=0,
        ckpt_shard_id=0,
        parse_workers=1,
    )


def test_producer_checkpoint_counts_no_article_whose_segment_is_deleted(tmp_path, seg_dir):
    """#3: a failing tar-boundary flush preserves both segments of the checkpointed batch."""
    tar = write_tar(tmp_path / "a.tar", {f"{v['pmcid']}.nxml": jats(**v) for v in CORPUS.values()})
    doc_ids = {f"tar://{tar}!/{v['pmcid']}.nxml" for v in CORPUS.values()}
    ckpt = tmp_path / "sqlite" / "build_checkpoint.json"
    conn = init_shard_db(shard_db_path(tmp_path / "sqlite", 0), 0)
    try:
        papers = FakeEmbedder(DIM)
        with pytest.raises(RuntimeError, match="out of memory"):
            _produce(tmp_path, tar, conn, papers, OutOfMemoryOnce())
        assert [len(batch) for batch in papers.calls] == [2, 1]  # one mid-tar flush
        assert load_checkpoint(ckpt, shard_id=0)["build_stream"][str(tar)] == 2
        stored = {row[0] for row in conn.execute("SELECT doc_id FROM papers")}
        assert len(stored) == 2
        for kind, key in [("papers", "doc_ids"), ("chunks", "paper_doc_ids")]:
            [path] = _glob_segment_files(seg_dir, kind)
            with np.load(path, allow_pickle=True) as segment:
                assert set(segment[key]) == stored

        # The normal incremental restart must recover even with the file table enabled.
        _produce(tmp_path, tar, conn, FakeEmbedder(DIM), FakeEmbedder(DIM))
    finally:
        conn.close()
    produced = set()
    for path in seg_dir.glob("paper_seg_*.npz"):
        with np.load(path, allow_pickle=True) as z:
            produced.update(str(d) for d in z["doc_ids"])
    assert produced == doc_ids
    assert load_checkpoint(ckpt, shard_id=0)["build_stream"][str(tar)] == len(CORPUS)
