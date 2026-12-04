"""Tests for litkit.index: exact search, ID replacement, approximate recall,
index-type detection, and saving and loading."""

import json
import os
import time
from functools import partial

import faiss
import numpy as np
import pytest

from conftest import jats, write_tar
from litkit.build import training
from litkit.build.indices import load_or_create_chunk_index
from litkit.concurrent.locking import FileLock
from litkit.index import io as index_io
from litkit.index.dedup import add_with_ids_dedup
from litkit.index.factory import flat_ip_index, hnsw_index, ivfpq_index, safe_pq_m
from litkit.index.ids import make_id_selector, safe_remove_ids
from litkit.index.introspection import faiss_present_ids, kind_and_core

DIM = 32


def _brute_force_top_k(base, queries, k):
    sims = queries @ base.T
    order = np.argsort(-sims, axis=1, kind="stable")[:, :k]
    return order, np.take_along_axis(sims, order, axis=1)


def _recall(index, base, queries, k, retrieved):
    truth, _ = _brute_force_top_k(base, queries, k)
    _, got = index.search(queries, retrieved)
    return float(np.mean([len(set(t) & set(g)) / k for t, g in zip(truth, got, strict=True)]))


# --------------------------------------------------------------------- exact


def test_flat_ip_index_matches_brute_force(unit_vectors):
    base, queries = unit_vectors(500, DIM), unit_vectors(20, DIM)
    index = flat_ip_index(DIM)
    index.add(base)
    scores, ids = index.search(queries, 10)
    order, sims = _brute_force_top_k(base, queries, 10)
    # Random float data has no ties, so the IDs must match exactly.
    np.testing.assert_array_equal(ids, order)
    # float32 dot products of unit vectors in 32 dimensions: error ~1e-7.
    np.testing.assert_allclose(scores, sims, rtol=0, atol=1e-5)


# ------------------------------------------------------------- add / dedup


def test_add_with_ids_dedup_replaces_vector_in_flat_index(unit_vectors):
    X = unit_vectors(4, DIM)
    index = faiss.IndexIDMap2(flat_ip_index(DIM))
    add_with_ids_dedup(index, [10, 20, 30], X[:3])
    added, ids = add_with_ids_dedup(index, [20], X[3:4])
    assert (added, ids.tolist()) == (1, [20])
    assert index.ntotal == 3
    assert faiss_present_ids(index) == {10, 20, 30}
    # ID 20 now holds the new vector, not the old one.
    np.testing.assert_allclose(index.reconstruct(20), X[3], atol=1e-6)


def test_add_with_ids_dedup_normalizes_without_touching_input(unit_vectors):
    index = faiss.IndexIDMap2(flat_ip_index(DIM))
    X = unit_vectors(1, DIM) * 5.0
    add_with_ids_dedup(index, [1], X)
    np.testing.assert_allclose(np.linalg.norm(index.reconstruct(1)), 1.0, rtol=1e-6)
    np.testing.assert_allclose(np.linalg.norm(X), 5.0, rtol=1e-6)


def test_add_with_ids_dedup_skip_dedup_keeps_both_vectors(unit_vectors):
    """Control: skip_dedup is only safe when no ID repeats (the --rebuild case)."""
    X = unit_vectors(2, DIM)
    index = faiss.IndexIDMap2(flat_ip_index(DIM))
    add_with_ids_dedup(index, [5], X[:1])
    add_with_ids_dedup(index, [5], X[1:], skip_dedup=True)
    assert index.ntotal == 2


def test_add_with_ids_dedup_adds_to_hnsw(unit_vectors):
    """Control: new IDs go into the default paper index type and can be found."""
    X = unit_vectors(3, DIM)
    index = faiss.IndexIDMap2(hnsw_index(DIM))
    added, ids = add_with_ids_dedup(index, [10, 20, 30], X)
    assert (added, ids.tolist(), index.ntotal) == (3, [10, 20, 30], 3)
    _, found = index.search(X, 1)
    assert found.ravel().tolist() == [10, 20, 30]


def test_add_with_ids_dedup_does_not_duplicate_in_hnsw(unit_vectors):
    X = unit_vectors(4, DIM)
    index = faiss.IndexIDMap2(hnsw_index(DIM))
    add_with_ids_dedup(index, [1, 2, 3], X[:3])
    added, ids = add_with_ids_dedup(index, [2, 2], X[2:4])
    assert (added, ids.tolist()) == (1, [2])
    assert faiss_present_ids(index) == {1, 2, 3}
    assert index.ntotal == 3
    np.testing.assert_allclose(index.reconstruct(2), X[3], atol=1e-6)
    np.testing.assert_allclose(index.reconstruct(3), X[2], atol=1e-6)


def test_dedup_rejects_invalid_ids_before_changing_hnsw(unit_vectors):
    index = faiss.IndexIDMap2(hnsw_index(DIM))
    X = unit_vectors(3, DIM)
    add_with_ids_dedup(index, [1, 2, 3], X)
    with pytest.raises(ValueError, match="one-dimensional"):
        add_with_ids_dedup(index, np.array([[2], [3]]), X[:2])
    assert index.ntotal == 3
    np.testing.assert_allclose(index.reconstruct(2), X[1], atol=1e-6)


def test_dedup_requires_persistent_external_id_map(unit_vectors):
    index = flat_ip_index(DIM)
    with pytest.raises(TypeError, match="IndexIDMap2"):
        add_with_ids_dedup(index, [37], unit_vectors(1, DIM))
    assert index.ntotal == 0


def test_safe_remove_ids(unit_vectors, capsys):
    X = unit_vectors(5, DIM)
    flat = faiss.IndexIDMap2(flat_ip_index(DIM))
    flat.add_with_ids(X, np.arange(5, dtype="int64"))
    assert safe_remove_ids(flat, make_id_selector([1, 3, 99])) == 2
    assert faiss_present_ids(flat) == {0, 2, 4}
    hnsw = faiss.IndexIDMap2(hnsw_index(DIM))
    hnsw.add_with_ids(X, np.arange(5, dtype="int64"))
    capsys.readouterr()
    assert safe_remove_ids(hnsw, make_id_selector([1])) == 0  # documented no-op
    assert hnsw.ntotal == 5
    assert capsys.readouterr().err == ""  # and silent


def test_ivfpq_removal_and_replacement_preserve_surviving_search_results(tmp_path, unit_vectors):
    import sqlite3
    from contextlib import closing

    from litkit.segments.ingest import ingest_chunk_segments

    core = ivfpq_index(DIM, nlist=4, m=4, bits=4)
    core.train(unit_vectors(960, DIM))
    core.nprobe = core.nlist
    index = faiss.IndexIDMap2(core)
    vectors = unit_vectors(8, DIM)
    ids = [101, 202, 303, 404, 505, 606, 707]
    index.add_with_ids(vectors[:7], np.array(ids, dtype=np.int64))
    scores, matches = index.search(vectors, len(ids))
    path = tmp_path / "chunks.faiss"
    with closing(sqlite3.connect(":memory:")) as db:
        db.execute("CREATE TABLE obsolete_chunk_vectors(id INTEGER PRIMARY KEY)")
        db.executemany("INSERT INTO obsolete_chunk_vectors VALUES (?)", [(202,), (404,)])
        ingest_chunk_segments(db, index, tmp_path, tmp_path / "faiss.lock", path)
        assert db.execute("SELECT COUNT(*) FROM obsolete_chunk_vectors").fetchone() == (0,)
    saved = faiss.read_index(str(path))
    keep = ~np.isin(matches, [202, 404])
    after_scores, after_matches = saved.search(vectors, 5)
    np.testing.assert_array_equal(after_matches, matches[keep].reshape(-1, 5))
    np.testing.assert_array_equal(after_scores, scores[keep].reshape(-1, 5))

    add_with_ids_dedup(saved, [303], vectors[7:])
    expected = faiss.clone_index(index)
    expected.reset()
    expected.add_with_ids(
        vectors[[0, 4, 5, 6, 7]], np.array([101, 505, 606, 707, 303], dtype=np.int64)
    )
    faiss.write_index(saved, str(path))
    for actual, reference in zip(
        faiss.read_index(str(path)).search(vectors, 5), expected.search(vectors, 5), strict=True
    ):
        np.testing.assert_array_equal(actual, reference)

    # An index saved after the historical native removal has already lost
    # part of its label mapping. Detect that damage before publishing a change.
    saved.remove_ids(np.array([505], dtype=np.int64))
    with pytest.raises(ValueError, match="IVF labels do not match"):
        safe_remove_ids(saved, make_id_selector([101]))


@pytest.mark.parametrize("kind", ["flat", "ivfpq"])
@pytest.mark.parametrize(
    "remove",
    [
        [],
        [7, 7, 7],  # repeated
        [3, 10**6],  # one not in the index
        [2**40 + 5, 2**33],  # above 32 bits
        list(range(0, 400, 3)),
    ],
)
def test_make_id_selector_removes_exactly_the_given_ids(unit_vectors, make_index, kind, remove):
    """Control for #14: the selector changed from IDSelectorArray to IDSelectorBatch,
    a Bloom filter in front of a hash set; it must still remove exactly these IDs."""
    ids = np.concatenate([np.arange(398), [2**40 + 5, 2**33]]).astype("int64")
    index = make_index(kind, unit_vectors(len(ids), DIM), ids)
    expected = set(ids.tolist()) - set(remove)
    assert safe_remove_ids(index, make_id_selector(remove)) == len(ids) - len(expected)
    assert faiss_present_ids(index) == expected


def test_ivf_removal_reads_the_ids_instead_of_testing_each_stored_id(unit_vectors, make_index):
    """IVF removal compacts the inverted lists itself, so it needs the IDs, not only a
    selector. Given only is_member(), it calls it from Python for every stored ID: 0.11 s
    per dedup at 1M vectors, even when nothing is removed."""
    ids = np.arange(400, dtype="int64")
    index = make_index("ivfpq", unit_vectors(len(ids), DIM), ids)
    selector = make_id_selector([3, 5])

    def per_stored_id(i):
        raise AssertionError("tested a stored ID in Python")

    selector.is_member = per_stored_id
    assert safe_remove_ids(index, selector) == 2
    assert faiss_present_ids(index) == set(ids.tolist()) - {3, 5}


def test_removing_many_ids_costs_about_as_much_as_removing_few(rng):
    """#14: remove_ids() tests every stored ID against the selector. IDSelectorArray
    scans its whole ID list for each test, so removing k IDs from N vectors cost
    O(N * k): about 300 times as long for 20,000 IDs as for 20 here."""
    n = 100_000
    X = rng.random((n, DIM), dtype=np.float32)

    def seconds(k):
        best = float("inf")
        for _ in range(3):
            index = faiss.IndexIDMap2(flat_ip_index(DIM))
            index.add_with_ids(X, np.arange(n, dtype="int64"))
            sel = make_id_selector(rng.choice(n, size=k, replace=False))
            t0 = time.perf_counter()
            removed = safe_remove_ids(index, sel)
            best = min(best, time.perf_counter() - t0)
            if removed != k:
                raise RuntimeError(f"removed {removed} of {k}")
        return best

    few, many = seconds(20), seconds(20_000)
    assert many < 10 * few + 0.01, (few, many)


# ------------------------------------------------------------- approximate


def test_hnsw_recall_and_rises_with_ef_search(unit_vectors):
    base, queries = unit_vectors(3000, DIM), unit_vectors(50, DIM)
    index = hnsw_index(DIM, M=16, ef_construction=100, ef_search=8)
    index.add(base)
    low = _recall(index, base, queries, k=10, retrieved=10)
    index.hnsw.efSearch = 64
    high = _recall(index, base, queries, k=10, retrieved=10)
    # Measured over 5 seeds: efSearch=8 gives 0.66-0.67, efSearch=64 gives 0.99-1.00.
    # 0.9 still fails a broken graph or metric (random IDs give ~0.003).
    assert high >= 0.9
    assert high > low


def test_ivfpq_recall_and_rises_with_nprobe(unit_vectors):
    base, queries = unit_vectors(3000, DIM), unit_vectors(50, DIM)
    # nlist=16 keeps training valid (FAISS wants ~39 points per centroid).
    index = ivfpq_index(DIM, nlist=16, m=16, bits=8)
    index.train(base)
    index.add(base)
    index.nprobe = 1
    low = _recall(index, base, queries, k=10, retrieved=50)
    index.nprobe = 16
    high = _recall(index, base, queries, k=10, retrieved=50)
    # 10@50 recall measured over 5 seeds: nprobe=1 gives 0.25-0.30, nprobe=16
    # (all lists) gives 1.00. PQ distance error is the only loss at nprobe=16.
    assert high >= 0.9
    assert high > low + 0.3


def test_ivfpq_index_uses_inner_product():
    assert ivfpq_index(DIM, nlist=4, m=8).metric_type == faiss.METRIC_INNER_PRODUCT
    assert hnsw_index(DIM).metric_type == faiss.METRIC_INNER_PRODUCT


@pytest.mark.parametrize(("dim", "m", "expected"), [(768, 64, 64), (768, 100, 96), (30, 8, 6)])
def test_safe_pq_m_divides_dimension(dim, m, expected):
    assert safe_pq_m(dim, m) == expected
    assert dim % expected == 0


def test_kind_and_core_through_wrappers(unit_vectors):
    ivf = ivfpq_index(DIM, nlist=4, m=8)
    assert kind_and_core(faiss.IndexIDMap2(flat_ip_index(DIM)))[0] == "flat"
    assert kind_and_core(faiss.IndexIDMap2(hnsw_index(DIM)))[0] == "hnsw"
    kind, core = kind_and_core(faiss.IndexIDMap2(ivf))
    assert kind == "ivf"
    assert core.nlist == 4  # the IVF core, not its quantizer


# --------------------------------------------------------------- save / load


@pytest.fixture
def faiss_lock(tmp_path):
    path = tmp_path / "faiss.writer.lock"

    def lock():
        return FileLock(path, faiss_lock_path=path)

    return lock


@pytest.fixture
def fresh_throttle(monkeypatch):
    monkeypatch.setattr(index_io, "_last_save_ts", {"papers": 0.0, "chunks": 0.0})
    monkeypatch.setattr(index_io, "_SAVE_MIN_SEC", 120)


def test_faiss_save_requires_lock(tmp_path, fresh_throttle):
    with pytest.raises(AssertionError, match="FAISS_LOCK"):
        index_io.faiss_save(flat_ip_index(DIM), tmp_path / "papers.faiss")


@pytest.fixture
def chunk_index_paths(tmp_path):
    db_lock = tmp_path / "db.lock"
    faiss_lock = tmp_path / "faiss.lock"
    return dict(
        chunk_index_path=tmp_path / "chunks.faiss",
        chunk_trained_flag=tmp_path / "chunks.trained.json",
        db_lock_path=db_lock,
        faiss_lock_path=faiss_lock,
        FileLock=partial(FileLock, db_lock_path=db_lock, faiss_lock_path=faiss_lock),
    )


@pytest.mark.parametrize("writer", [True, False], ids=["writer", "nonwriter"])
def test_creating_missing_flat_index_with_stale_marker(
    tmp_path, fresh_throttle, chunk_index_paths, writer
):
    paths = chunk_index_paths
    path = paths["chunk_index_path"]
    flag = paths["chunk_trained_flag"]
    flag.write_text("stale")
    with paths["FileLock"](paths["faiss_lock_path"]):
        index_io.faiss_save_force(flat_ip_index(DIM), tmp_path / "previous.faiss")

    def open_index():
        return load_or_create_chunk_index(
            **paths, chunk_dim=DIM, chunks_index="flat", ivf_nlist=4, pq_m=8, is_faiss_writer=writer
        )

    if writer:
        _, needs_training = open_index()
        assert not needs_training
        assert kind_and_core(index_io.faiss_load(path))[0] == "flat"
        assert not flag.exists()
    else:
        with pytest.raises(RuntimeError, match="CHUNK index does not exist"):
            open_index()
        assert not path.exists()
        assert flag.read_text() == "stale"


@pytest.mark.parametrize("writer", [True, False], ids=["writer", "nonwriter"])
@pytest.mark.parametrize("body", [(), ("Some training text.",)], ids=["empty", "undersized"])
def test_flat_training_fallback_persists_only_for_writer(
    tmp_path, fake_embedder, fresh_throttle, chunk_index_paths, writer, body
):
    archive = tmp_path / "sample.tar"
    write_tar(archive, {"paper.xml": jats(title="Title only", paragraphs=body)})
    paths = chunk_index_paths
    path = paths["chunk_index_path"]
    flag = paths["chunk_trained_flag"]
    flag.write_text("previous training")
    with paths["FileLock"](paths["faiss_lock_path"]):
        index_io.faiss_save_force(ivfpq_index(DIM, nlist=4, m=8), path)

    index = training.train_ivfpq_index(
        chunk_dim=DIM,
        chunk_embedder=fake_embedder,
        tar_dir=tmp_path,
        tar_manifest=None,
        ivf_nlist=4,
        pq_m=8,
        nprobe=None,
        is_faiss_writer=writer,
        **paths,
    )
    assert kind_and_core(index)[0] == "flat"
    assert kind_and_core(index_io.faiss_load(path))[0] == ("flat" if writer else "ivf")
    if writer:
        assert not flag.exists()
    else:
        assert flag.read_text() == "previous training"


@pytest.mark.parametrize("write_error", [False, True], ids=["saved", "disk-full"])
def test_ivfpq_training_publishes_flag_only_after_index_is_saved(
    tmp_path, fake_embedder, fresh_throttle, chunk_index_paths, monkeypatch, write_error
):
    # A two-bit codebook keeps real FAISS training small enough for the default suite.
    monkeypatch.setattr(training, "PQ_BITS", 2)
    monkeypatch.setenv("LITKIT_TRAIN_PER_PAPER", "800")
    paragraphs = [f"sample {i}" for i in range(800)]
    write_tar(tmp_path / "sample.tar", {"paper.xml": jats(title="Samples", paragraphs=paragraphs)})
    paths = chunk_index_paths
    path = paths["chunk_index_path"]
    flag = paths["chunk_trained_flag"]
    with paths["FileLock"](paths["faiss_lock_path"]):
        index_io.faiss_save_force(flat_ip_index(DIM), path)

    def train():
        return training.train_ivfpq_index(
            chunk_dim=DIM,
            chunk_embedder=fake_embedder,
            tar_dir=tmp_path,
            tar_manifest=None,
            ivf_nlist=16,
            pq_m=1,
            nprobe=1,
            train_samples=800,
            chunk_target_chars=1,
            chunk_min_chars=0,
            chunk_overlap=0,
            **paths,
        )

    if write_error:

        def disk_full(index, path):
            raise OSError("disk full")

        monkeypatch.setattr(index_io, "_write_index_atomically", disk_full)
        with pytest.raises(OSError, match="disk full"):
            train()
        assert kind_and_core(index_io.faiss_load(path))[0] == "flat"
        assert not flag.exists()
    else:
        train()
        saved = index_io.faiss_load(path)
        assert kind_and_core(saved)[0] == "ivf"
        assert saved.is_trained
        assert json.loads(flag.read_text())["n"] == 800


def test_faiss_save_is_throttled_per_label(tmp_path, faiss_lock, fresh_throttle, unit_vectors):
    index = flat_ip_index(DIM)
    with faiss_lock():
        assert index_io.faiss_save(index, tmp_path / "papers.faiss") is True
        index.add(unit_vectors(1, DIM))
        # A second papers save within _SAVE_MIN_SEC is skipped; the file keeps ntotal=0.
        assert index_io.faiss_save(index, tmp_path / "papers.faiss") is False
        assert index_io.faiss_load(tmp_path / "papers.faiss").ntotal == 0
        # The throttle is per label, so a chunks save still goes through.
        assert index_io.faiss_save(index, tmp_path / "chunks.faiss") is True
        assert index_io.faiss_save_force(index, tmp_path / "papers.faiss") is True
    assert index_io.faiss_load(tmp_path / "papers.faiss").ntotal == 1
    assert not list(tmp_path.glob("*.tmp"))


@pytest.mark.parametrize("kind", ["flat", "hnsw", "ivfpq"])
def test_save_load_round_trip_gives_identical_search(
    tmp_path, faiss_lock, fresh_throttle, unit_vectors, make_index, kind
):
    base, queries = unit_vectors(1000, DIM), unit_vectors(10, DIM)
    ids = np.arange(1000, dtype="int64") * 7 + 3  # non-contiguous external IDs
    index = make_index(kind, base, ids)
    path = tmp_path / "chunks.faiss"
    with faiss_lock():
        index_io.faiss_save_force(index, path)
    loaded = index_io.faiss_load(path)
    scores0, ids0 = index.search(queries, 5)
    scores1, ids1 = loaded.search(queries, 5)
    np.testing.assert_array_equal(ids1, ids0)
    np.testing.assert_array_equal(scores1, scores0)  # same index, same bits
    assert set(ids1.ravel()) <= set(ids.tolist())


def test_faiss_load_cached_reloads_after_file_changes(tmp_path, faiss_lock, unit_vectors):
    path = tmp_path / "papers.faiss"
    a = flat_ip_index(DIM)
    with faiss_lock():
        index_io.faiss_save_force(a, path)
    index_io.clear_faiss_cache()
    assert index_io.faiss_load_cached(path).ntotal == 0
    assert index_io.faiss_load_cached(path) is index_io.faiss_load_cached(path)
    original_mtime = path.stat().st_mtime_ns
    a.add(unit_vectors(3, DIM))
    with faiss_lock():
        index_io.faiss_save_force(a, path)
    # A copied release can retain the previous file's modification time.
    st = path.stat()
    os.utime(path, ns=(st.st_atime_ns, original_mtime))
    assert index_io.faiss_load_cached(path).ntotal == 3
    index_io.clear_faiss_cache()
