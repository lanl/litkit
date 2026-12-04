"""Multi-node builds end to end: producers write shard databases and embedding
segments, then a consumer merges and indexes them.

Runs the real CLI in subprocesses with the fake embedders of run_litkit_fake.py.
"""

import json
import os
import re
import shutil
import signal
import sqlite3
import subprocess
import sys
import time
from pathlib import Path

import faiss
import numpy as np
import pytest

from conftest import CORPUS, downgrade_to_0_3_33, jats, write_tar
from litkit.index.introspection import faiss_present_ids

RUNNER = Path(__file__).with_name("run_litkit_fake.py")
REPO = Path(__file__).resolve().parents[2]
# --init-indices-only creates 768-dimensional indices, the real models' size.
FAKE_DIM = "768"
INDEXES = ["--chunks-index", "flat", "--papers-index", "hnsw"]
NUM_SHARDS = 2


def litkit(workspace, *args):
    env = dict(os.environ, LITKIT_WORKSPACE=str(workspace), FAKE_EMBED_DIM=FAKE_DIM)
    return subprocess.run(
        [sys.executable, str(RUNNER), *args],
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )


def _ok(proc):
    assert proc.returncode == 0, proc.stderr[-2000:]
    return proc


@pytest.fixture
def tars(tmp_path):
    """Two tars, so that each of the two producers gets one."""
    d = tmp_path / "tars"
    d.mkdir()
    members = [(f"{k}/{v['pmcid']}.nxml", jats(**v)) for k, v in CORPUS.items()]
    write_tar(d / "a.tar", dict(members[:2]))
    write_tar(d / "b.tar", dict(members[2:]))
    return d


def _producer(ws, tars, shard_id):
    return litkit(
        ws,
        "--embed-producer",
        "--build-only",
        "--shard-id",
        str(shard_id),
        "--num-shards",
        str(NUM_SHARDS),
        "--embed-outdir",
        str(ws / "emb_segments"),
        "--tar-dir",
        str(tars),
    )


def _markers(seg_dir):
    return sorted(p.name for p in seg_dir.glob("producer_*.done"))


def test_multi_node_build_indexes_every_shard_and_removes_markers(isolated_env, tars):
    ws = isolated_env
    seg_dir = ws / "emb_segments"
    _ok(litkit(ws, "--faiss-writer", "--init-indices-only", *INDEXES))
    for shard_id in range(NUM_SHARDS):
        _ok(_producer(ws, tars, shard_id))
    assert _markers(seg_dir) == ["producer_0.done", "producer_1.done"]

    consumer = ["--faiss-writer", "--num-shards", str(NUM_SHARDS), "--embed-outdir", str(seg_dir)]
    _ok(litkit(ws, *consumer, "--consume-only", *INDEXES))
    n_papers = len(CORPUS)
    assert faiss.read_index(str(ws / "indices" / "papers.faiss")).ntotal == n_papers
    assert faiss.read_index(str(ws / "indices" / "chunks.faiss")).ntotal == 2 * n_papers
    # Every segment and marker is consumed (#5), and the shard databases are merged.
    from litkit.db.handoff import output_markers
    from litkit.segments.checkpoint import load_checkpoint

    remaining = {seg_dir / "build_meta.json"}
    for shard in range(NUM_SHARDS):
        checkpoint = load_checkpoint(ws / "sqlite" / "build_checkpoint.json", shard_id=shard)
        remaining.update(output_markers(checkpoint, seg_dir, seg_dir))
    assert set(seg_dir.iterdir()) == remaining
    assert list((ws / "sqlite").glob("litkit_shard_*.sqlite3")) == []

    # Leftover markers blocked this as "Prior multi-node run (not consumed)" (#5).
    rebuild = ["--build-only", "--rebuild", "--tar-dir", str(tars), *INDEXES]
    _ok(litkit(ws, *consumer, *rebuild))


def test_producer_removes_its_stale_marker_when_it_starts(isolated_env, tars):
    """#5: a marker left by an earlier run tells the consumer that this shard is finished
    while it is still running. Even a producer that then fails must not leave it."""
    ws = isolated_env
    seg_dir = ws / "emb_segments"
    seg_dir.mkdir()
    for shard_id in range(NUM_SHARDS):
        (seg_dir / f"producer_{shard_id}.done").write_text("stale\n")
    # Make producer 0 fail right after it starts: its shard database can't be opened.
    (ws / "sqlite" / "litkit_shard_00.sqlite3").mkdir(parents=True)

    proc = _producer(ws, tars, 0)
    assert proc.returncode != 0
    assert "unable to open database file" in proc.stderr
    assert _markers(seg_dir) == ["producer_1.done"]  # another producer's marker stays


def _script_lines(name):
    return (REPO / name).read_text(encoding="utf-8").splitlines()


def test_multi_node_script_clears_markers_before_starting_producers():
    """#5: with local staging, the default, producers write their markers locally and
    rsync them to the shared emb_segments/ at the end, so they can't remove an old one
    there. The script removes them before it starts any producer."""
    lines = _script_lines("vector_build_multi.sbatch")
    clear = [
        i
        for i, line in enumerate(lines)
        if line.startswith("rm -f") and '/emb_segments"/producer_*.done' in line
    ]
    start = lines.index("PRODUCER_PIDS=()")
    assert clear and clear[0] < start


@pytest.mark.skipif(os.name == "nt", reason="runs the resume script's shell commands")
def test_resume_script_detects_claimed_segments(tmp_path):
    """#2: a claimed segment alone must still cause the script to start the consumer."""
    lines = _script_lines("vector_resume_consumer.sbatch")
    commands = [
        next(line for line in lines if line.startswith(prefix))
        for prefix in ("discovery=", "n_shards=")
    ]
    (tmp_path / "chunk_seg_3_0_bbbb.npz.ingesting").touch()
    count = subprocess.run(
        ["bash", "-c", "\n".join([*commands, 'echo "$n_shards"'])],
        env=dict(os.environ, SEG_DIR=str(tmp_path), LITKIT_REPO=str(REPO)),
        capture_output=True,
        text=True,
        check=True,
    )
    assert int(count.stdout) == 4


def _one_shard_producer(ws, tar_dir, seg_dir):
    return litkit(
        ws,
        "--embed-producer",
        "--build-only",
        "--shard-id",
        "0",
        "--num-shards",
        "1",
        "--embed-outdir",
        str(seg_dir),
        "--tar-dir",
        str(tar_dir),
    )


def _clean_up(seg_dir, how):
    """Remove the directory, start a new one, or copy its files as `cp dir/* new/` does,
    which leaves out the dotfiles that mark it as the producer's output."""
    if how == "removed":
        shutil.rmtree(seg_dir)
        return seg_dir
    new = seg_dir.with_name("emb_segments_new")
    if how == "copied":
        new.mkdir()
        for path in seg_dir.iterdir():
            if not path.name.startswith("."):
                shutil.copy2(path, new / path.name)
    return new


@pytest.mark.parametrize("how", ["removed", "moved", "copied"])
def test_producer_adds_archives_after_its_consumed_segment_directory_is_cleaned_up(
    isolated_env, tars, tmp_path, how
):
    """Once the consumer has indexed every segment and row, nothing depends on the segment
    directory any more. A producer refused every later run of the shard ("The checkpoint
    does not belong to the segment directory") until a full rebuild."""
    ws = isolated_env
    seg_dir = ws / "emb_segments"
    tar_dir = tmp_path / "incoming"
    tar_dir.mkdir()
    (tars / "a.tar").rename(tar_dir / "a.tar")
    _ok(litkit(ws, "--faiss-writer", "--init-indices-only", *INDEXES))
    consume = ["--faiss-writer", "--num-shards", "1", "--consume-only", *INDEXES]
    _ok(_one_shard_producer(ws, tar_dir, seg_dir))
    _ok(litkit(ws, *consume, "--embed-outdir", str(seg_dir)))

    seg_dir = _clean_up(seg_dir, how)
    (tars / "b.tar").rename(tar_dir / "b.tar")
    _ok(_one_shard_producer(ws, tar_dir, seg_dir))
    _ok(litkit(ws, *consume, "--embed-outdir", str(seg_dir)))
    assert faiss.read_index(str(ws / "indices" / "papers.faiss")).ntotal == len(CORPUS)
    assert faiss.read_index(str(ws / "indices" / "chunks.faiss")).ntotal == 2 * len(CORPUS)


@pytest.mark.parametrize("how", ["removed", "moved", "copied"])
def test_producer_refuses_a_new_segment_directory_before_its_segments_are_consumed(
    isolated_env, tars, how
):
    """Control: segments not yet consumed would be stranded in the old directory, or
    consumed twice from a copy."""
    ws = isolated_env
    seg_dir = ws / "emb_segments"
    _ok(litkit(ws, "--faiss-writer", "--init-indices-only", *INDEXES))
    (tars / "b.tar").unlink()
    _ok(_one_shard_producer(ws, tars, seg_dir))
    proc = _one_shard_producer(ws, tars, _clean_up(seg_dir, how))
    assert proc.returncode != 0
    assert "does not belong to the segment directory" in proc.stderr


@pytest.mark.parametrize("retained", [False, True], ids=["shard deleted", "shard retained"])
@pytest.mark.parametrize("how", ["removed", "moved", "copied"])
def test_producer_and_consumer_rerun_after_the_consumed_segment_directory_is_cleaned_up(
    isolated_env, tars, tmp_path, how, retained
):
    """With nothing new to embed, a producer whose shard database survived (a failed
    delete) skips every archive and writes no markers, so the consumer's merge, too, must
    accept the cleaned-up directory."""
    ws = isolated_env
    seg_dir = ws / "emb_segments"
    consume = ["--faiss-writer", "--num-shards", "1", "--consume-only", *INDEXES]
    shard = ws / "sqlite" / "litkit_shard_00.sqlite3"
    _ok(litkit(ws, "--faiss-writer", "--init-indices-only", *INDEXES))
    _ok(_one_shard_producer(ws, tars, seg_dir))
    shutil.copy2(shard, tmp_path / shard.name)
    _ok(litkit(ws, *consume, "--embed-outdir", str(seg_dir)))
    if retained:
        shutil.copy2(tmp_path / shard.name, shard)

    seg_dir = _clean_up(seg_dir, how)
    _ok(_one_shard_producer(ws, tars, seg_dir))
    _ok(litkit(ws, *consume, "--embed-outdir", str(seg_dir)))
    assert faiss.read_index(str(ws / "indices" / "papers.faiss")).ntotal == len(CORPUS)
    assert faiss.read_index(str(ws / "indices" / "chunks.faiss")).ntotal == 2 * len(CORPUS)


@pytest.mark.parametrize("table", ["papers", "chunks"])
def test_producer_refuses_a_new_segment_directory_while_merged_rows_wait_for_vectors(
    isolated_env, tars, table
):
    """Control: a consumer that merged the shard database but stopped before indexing
    its segments leaves rows at in_index=0. Their vectors are still in the old directory."""
    import sqlite3

    ws = isolated_env
    seg_dir = ws / "emb_segments"
    _ok(litkit(ws, "--faiss-writer", "--init-indices-only", *INDEXES))
    _ok(_one_shard_producer(ws, tars, seg_dir))
    _ok(
        litkit(
            ws,
            "--faiss-writer",
            "--num-shards",
            "1",
            "--consume-only",
            *INDEXES,
            "--embed-outdir",
            str(seg_dir),
        )
    )
    with sqlite3.connect(ws / "sqlite" / "litkit.sqlite3") as db:
        db.execute(f"UPDATE {table} SET in_index=0 WHERE id=(SELECT MIN(id) FROM {table})")
    proc = _one_shard_producer(ws, tars, _clean_up(seg_dir, "removed"))
    assert proc.returncode != 0
    assert "does not belong to the segment directory" in proc.stderr


@pytest.mark.parametrize("how", ["removed", "moved", "copied"])
def test_producer_refuses_a_new_segment_directory_after_a_batch_the_consumer_has_not_merged(
    isolated_env, tars, tmp_path, how
):
    """Control: after a consumed run, the producer publishes another archive into the
    same directory. Every merged row is indexed, but the new batch's segments are only in
    the old directory."""
    ws = isolated_env
    seg_dir = ws / "emb_segments"
    tar_dir = tmp_path / "incoming"
    tar_dir.mkdir()
    (tars / "a.tar").rename(tar_dir / "a.tar")
    _ok(litkit(ws, "--faiss-writer", "--init-indices-only", *INDEXES))
    _ok(_one_shard_producer(ws, tar_dir, seg_dir))
    _ok(
        litkit(
            ws,
            "--faiss-writer",
            "--num-shards",
            "1",
            "--consume-only",
            *INDEXES,
            "--embed-outdir",
            str(seg_dir),
        )
    )
    (tars / "b.tar").rename(tar_dir / "b.tar")
    _ok(_one_shard_producer(ws, tar_dir, seg_dir))
    proc = _one_shard_producer(ws, tar_dir, _clean_up(seg_dir, how))
    assert proc.returncode != 0
    assert "does not belong to the segment directory" in proc.stderr


STOP_AFTER_COMMIT = """
import runpy, sys
from litkit.build.publication import BatchPublication

def stop(*args):
    raise SystemExit("stopped after the commit")

BatchPublication._finish = stop
sys.argv = sys.argv[1:]
runpy.run_path(sys.argv[0], run_name="__main__")
"""


def test_producer_refuses_a_new_segment_directory_while_a_committed_batch_is_unpublished(
    isolated_env, tars, tmp_path
):
    """Control: a producer stopped between committing a batch and moving its staged files
    into place must finish in the directory that holds them."""
    ws = isolated_env
    seg_dir = ws / "emb_segments"
    tar_dir = tmp_path / "incoming"
    tar_dir.mkdir()
    (tars / "a.tar").rename(tar_dir / "a.tar")
    _ok(litkit(ws, "--faiss-writer", "--init-indices-only", *INDEXES))
    _ok(_one_shard_producer(ws, tar_dir, seg_dir))
    _ok(
        litkit(
            ws,
            "--faiss-writer",
            "--num-shards",
            "1",
            "--consume-only",
            *INDEXES,
            "--embed-outdir",
            str(seg_dir),
        )
    )
    (tars / "b.tar").rename(tar_dir / "b.tar")
    args = [
        "--embed-producer",
        "--build-only",
        "--shard-id",
        "0",
        "--num-shards",
        "1",
        "--tar-dir",
        str(tar_dir),
    ]
    env = dict(os.environ, LITKIT_WORKSPACE=str(ws), FAKE_EMBED_DIM=FAKE_DIM)
    stopped = subprocess.run(
        [
            sys.executable,
            "-c",
            STOP_AFTER_COMMIT,
            str(RUNNER),
            *args,
            "--embed-outdir",
            str(seg_dir),
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert "stopped after the commit" in stopped.stderr, stopped.stderr[-2000:]
    proc = _one_shard_producer(ws, tar_dir, _clean_up(seg_dir, "copied"))
    assert proc.returncode != 0
    assert "does not belong to the segment directory" in proc.stderr


@pytest.mark.parametrize("retained", [False, True], ids=["shard deleted", "shard retained"])
def test_node_local_producer_continues_after_shared_segment_directory_is_cleaned_up(
    isolated_env, tars, tmp_path, monkeypatch, retained
):
    """The node-local handoff checks the shared directory when it seeds a node and
    again when it copies the shard back. Seeded from a retained shard database, a node
    with nothing new skips every archive and writes no markers."""
    from litkit.db import handoff

    shared = isolated_env
    tar_dir = tmp_path / "incoming"
    tar_dir.mkdir()
    (tars / "a.tar").rename(tar_dir / "a.tar")
    consume = ["--faiss-writer", "--num-shards", "1", "--consume-only", *INDEXES]
    _ok(litkit(shared, "--faiss-writer", "--init-indices-only", *INDEXES))
    monkeypatch.setenv("LITKIT_MERGED_DB", str(shared / "sqlite" / "litkit.sqlite3"))
    for run in range(3):
        if run == 1:  # cleaned up; nothing new to embed
            shutil.rmtree(shared / "emb_segments")
            (shared / "emb_segments").mkdir()
        if run == 2:
            (tars / "b.tar").rename(tar_dir / "b.tar")
        local = tmp_path / f"node-{run}"
        (local / "sqlite").mkdir(parents=True)
        (local / "emb_segments").mkdir()
        assert handoff.prepare_local_shard(local, shared, 0)
        _ok(_one_shard_producer(local, tar_dir, local / "emb_segments"))
        handoff.copy_handoff(local, shared, 0)
        shard = shared / "sqlite" / "litkit_shard_00.sqlite3"
        if retained:
            shutil.copy2(shard, tmp_path / shard.name)
        _ok(litkit(shared, *consume))
        if retained:
            shutil.copy2(tmp_path / shard.name, shard)
    assert faiss.read_index(str(shared / "indices" / "papers.faiss")).ntotal == len(CORPUS)
    assert faiss.read_index(str(shared / "indices" / "chunks.faiss")).ntotal == 2 * len(CORPUS)


def _revise(tar_dir, name="c.tar"):
    """The first CORPUS article again, under a new archive path, with new text but the
    same number of passages, so that the merge updates its rows in place."""
    key, fields = next(iter(CORPUS.items()))
    revised = dict(
        fields,
        title=fields["title"] + " revised",
        paragraphs=[p.replace(" ", " revised ", 1) for p in fields["paragraphs"]],
    )
    write_tar(tar_dir / name, {f"{key}/{fields['pmcid']}.v2.nxml": jats(**revised)})
    return fields["pmcid"]


def _vectors_match_text(ws, *, duplicates=False):
    """Every stored vector is the fake embedding of its row's current text. With
    duplicates, an ID stored more than once needs only one current vector (#7)."""
    import sqlite3

    import numpy as np

    from conftest import FakeEmbedder

    embedder = FakeEmbedder(int(FAKE_DIM))
    bad = {}
    with sqlite3.connect(ws / "sqlite" / "litkit.sqlite3") as db:
        for table, column in (("papers", "embedding_text"), ("chunks", "text")):
            index = faiss.read_index(str(ws / "indices" / f"{table}.faiss"))
            ids = faiss.vector_to_array(index.id_map)
            texts = dict(db.execute(f"SELECT id, {column} FROM {table}"))
            core = faiss.downcast_index(index.index)
            stored = core.reconstruct_n(0, index.ntotal)
            # A paper's input is embedding_text when the producer recorded it.
            known = [n for n, i in enumerate(ids) if texts[int(i)] is not None]
            expected = embedder.encode([texts[int(ids[n])] for n in known]).astype("float32")
            faiss.normalize_L2(expected)
            matches = {}
            for n, b in zip(known, expected, strict=True):
                matches.setdefault(int(ids[n]), []).append(np.allclose(stored[n], b, atol=1e-3))
            test = any if duplicates else all
            bad[table] = sorted(i for i, found in matches.items() if not test(found))
    return bad


@pytest.mark.parametrize("damage", ["lost", "unverified"])
@pytest.mark.parametrize("papers_index", ["flat", "hnsw"])
def test_consumer_never_keeps_an_old_vector_under_revised_text(
    isolated_env, tars, tmp_path, damage, papers_index
):
    """A revision's merge rewrites the paper and its passages in place. If the revision's
    segments are lost, or carry no evidence of the text they embed, the old vectors must
    not keep answering queries under the new text, and the consumer must not report
    success."""
    import sqlite3

    import numpy as np

    ws = isolated_env
    seg_dir = ws / "emb_segments"
    indexes = ["--chunks-index", "flat", "--papers-index", papers_index]
    consume = [
        "--faiss-writer",
        "--num-shards",
        "1",
        "--consume-only",
        *indexes,
        "--embed-outdir",
        str(seg_dir),
    ]
    _ok(litkit(ws, "--faiss-writer", "--init-indices-only", *indexes))
    _ok(_one_shard_producer(ws, tars, seg_dir))
    _ok(litkit(ws, *consume))
    pmcid = _revise(tars)
    _ok(_one_shard_producer(ws, tars, seg_dir))
    for path in seg_dir.glob("*_seg_*.npz"):
        if damage == "lost":
            path.unlink()
        else:
            with np.load(path, allow_pickle=True) as segment:
                fields = {k: segment[k] for k in segment.files if k != "text_hashes"}
            np.savez(path.with_name("stripped.npz"), **fields)
            path.with_name("stripped.npz").replace(path)

    proc = litkit(ws, *consume)
    assert proc.returncode != 0
    assert "1 papers and 2 passages have no vector" in proc.stderr
    assert _vectors_match_text(ws) == {"papers": [], "chunks": []}
    with sqlite3.connect(ws / "sqlite" / "litkit.sqlite3") as db:
        (paper,) = db.execute("SELECT id FROM papers WHERE pmcid=?", (pmcid,)).fetchone()
        passages = [r[0] for r in db.execute("SELECT id FROM chunks WHERE paper_id=?", (paper,))]
    for table, revised in (("papers", [paper]), ("chunks", passages)):
        index = faiss.read_index(str(ws / "indices" / f"{table}.faiss"))
        assert not set(revised) & set(faiss.vector_to_array(index.id_map).tolist())
    _ok(litkit(ws, "--faiss-writer", "--reconcile-only", *indexes))
    assert _vectors_match_text(ws) == {"papers": [], "chunks": []}
    assert faiss.read_index(str(ws / "indices" / "papers.faiss")).ntotal == len(CORPUS)
    assert faiss.read_index(str(ws / "indices" / "chunks.faiss")).ntotal == 2 * len(CORPUS)


COUNT_CALLS = """
import importlib, runpy, sys
module, name = sys.argv[1].rsplit(".", 1)
module = importlib.import_module(module)
original = getattr(module, name)

def counted(*args, **kwargs):
    print("CALLED", name, file=sys.stderr, flush=True)
    return original(*args, **kwargs)

setattr(module, name, counted)
sys.argv = sys.argv[2:]
runpy.run_path(sys.argv[0], run_name="__main__")
"""


def _counting(ws, target, *args):
    """Run the CLI and count the calls to the function at the dotted path target."""
    env = dict(os.environ, LITKIT_WORKSPACE=str(ws), FAKE_EMBED_DIM=FAKE_DIM)
    proc = _ok(
        subprocess.run(
            [sys.executable, "-c", COUNT_CALLS, target, str(RUNNER), *args],
            env=env,
            capture_output=True,
            text=True,
            timeout=120,
        )
    )
    return proc.stderr.count("CALLED " + target.rsplit(".", 1)[1])


def test_consumer_rebuilds_the_hnsw_paper_index_once_for_revisions_in_many_segments(
    isolated_env, tmp_path
):
    """Each archive becomes its own segment. Rebuilding the graph for every segment that
    revises a paper took 105 s per segment at 20k papers."""
    ws = isolated_env
    seg_dir = ws / "emb_segments"
    tar_dir = tmp_path / "incoming"
    tar_dir.mkdir()
    members = [(f"{k}/{v['pmcid']}.nxml", jats(**v)) for k, v in CORPUS.items()]
    for n, (name, text) in enumerate(members):
        write_tar(tar_dir / f"{n}.tar", {name: text})
    consume = [
        "--faiss-writer",
        "--num-shards",
        "1",
        "--consume-only",
        *INDEXES,
        "--embed-outdir",
        str(seg_dir),
    ]
    _ok(litkit(ws, "--faiss-writer", "--init-indices-only", *INDEXES))
    _ok(_one_shard_producer(ws, tar_dir, seg_dir))
    _ok(litkit(ws, *consume))
    for n, (key, fields) in enumerate(CORPUS.items()):
        revised = dict(fields, title=fields["title"] + " revised")
        write_tar(tar_dir / f"r{n}.tar", {f"{key}/{fields['pmcid']}.v2.nxml": jats(**revised)})
    _ok(_one_shard_producer(ws, tar_dir, seg_dir))
    assert len(list(seg_dir.glob("paper_seg_*.npz"))) == len(CORPUS)
    assert _counting(ws, "litkit.segments.ingest.copy_hnsw_without_ids", *consume) == 1
    assert _vectors_match_text(ws) == {"papers": [], "chunks": []}
    assert faiss.read_index(str(ws / "indices" / "papers.faiss")).ntotal == len(CORPUS)


STOP_BEFORE_RECONCILE = """
import os, runpy, sys
import litkit.cli as cli

def stop(*args, **kwargs):
    print("stopped before the final save", file=sys.stderr, flush=True)
    os._exit(1)

cli.reconcile_sqlite_flags_with_faiss = stop
sys.argv = sys.argv[1:]
runpy.run_path(sys.argv[0], run_name="__main__")
"""


@pytest.mark.parametrize("papers_index", ["flat", "hnsw"])
def test_writer_killed_before_its_throttled_save_keeps_a_revision_vector(
    isolated_env, tmp_path, papers_index
):
    """A writer batch that revises a paper commits its rows with the save that holds the
    new vector, past the save throttle. Killed before the next throttled save (a time
    limit, an out-of-memory kill), the restart otherwise finds the row marked indexed
    beside only the old vector, which nothing replaces."""
    ws = isolated_env
    tar_dir = tmp_path / "incoming"
    tar_dir.mkdir()
    items = list(CORPUS.items())
    write_tar(tar_dir / "a.tar", {f"{k}/{v['pmcid']}.nxml": jats(**v) for k, v in items[:2]})
    indexes = ["--chunks-index", "flat", "--papers-index", papers_index]
    build = [
        "--faiss-writer",
        "--tar-dir",
        str(tar_dir),
        "--paper-batch",
        "1",
        "--chunk-batch",
        "1",
        *indexes,
    ]
    _ok(litkit(ws, "--rebuild", *build))
    key, fields = items[2]
    write_tar(
        tar_dir / "b.tar", {f"{key}/{fields['pmcid']}.nxml": jats(**fields)}
    )  # takes the first save
    key, fields = items[0]
    revised = dict(fields, title=fields["title"] + " revised")
    write_tar(tar_dir / "r.tar", {f"{key}/{fields['pmcid']}.v2.nxml": jats(**revised)})
    env = dict(os.environ, LITKIT_WORKSPACE=str(ws), FAKE_EMBED_DIM=FAKE_DIM)
    stopped = subprocess.run(
        [sys.executable, "-c", STOP_BEFORE_RECONCILE, str(RUNNER), "--update", *build],
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert "stopped before the final save" in stopped.stderr, stopped.stderr[-2000:]
    (ws / "sqlite" / "faiss_writer.guard").unlink(missing_ok=True)
    _ok(litkit(ws, "--faiss-writer", "--reconcile-only", *indexes))
    assert _vectors_match_text(ws) == {
        "papers": [],
        "chunks": [],
    }


@pytest.mark.parametrize("old_duplicate", [False, True])
def test_reconcile_repairs_worker_revision_and_legacy_graph(isolated_env, tmp_path, old_duplicate):
    ws = isolated_env
    tars = tmp_path / "incoming"
    tars.mkdir()
    fields = next(iter(CORPUS.values()))
    write_tar(tars / "a.tar", {"a.xml": jats(**fields)})
    indexes = ["--chunks-index", "flat", "--papers-index", "hnsw"]
    _ok(litkit(ws, "--rebuild", "--faiss-writer", "--tar-dir", str(tars), *indexes))
    if old_duplicate:
        path = ws / "indices" / "papers.faiss"
        index = faiss.read_index(str(path))
        # A pre-fix graph can contain a stale node under a current paper ID.
        index.add_with_ids(-index.reconstruct(1).reshape(1, -1), np.array([1], dtype="int64"))
        faiss.write_index(index, str(path))
    else:
        revision = dict(fields, title="Revised article", paragraphs=["Replacement passage " * 15])
        write_tar(tars / "b.tar", {"b.xml": jats(**revision)})
        _ok(litkit(ws, "--update", "--tar-dir", str(tars), *indexes))
    _ok(litkit(ws, "--faiss-writer", "--reconcile-only", *indexes))
    assert _vectors_match_text(ws) == {"papers": [], "chunks": []}
    with sqlite3.connect(ws / "sqlite" / "litkit.sqlite3") as conn:
        for table in ("papers", "chunks"):
            ids = [r[0] for r in conn.execute(f"SELECT id FROM {table} ORDER BY id")]
            saved = faiss.read_index(str(ws / "indices" / f"{table}.faiss"))
            assert sorted(faiss.vector_to_array(saved.id_map)) == ids


def test_consumer_detects_duplicate_labels_and_rejects_a_stale_body(tmp_path, isolated_env):
    ws = isolated_env
    tars = tmp_path / "incoming"
    tars.mkdir()
    segments = tmp_path / "segments"
    fields = next(iter(CORPUS.values()))
    write_tar(tars / "a.tar", {"a.xml": jats(**fields)})
    _ok(litkit(ws, "--faiss-writer", "--init-indices-only", *INDEXES))
    _ok(_one_shard_producer(ws, tars, segments))
    old = next(segments.glob("chunk_seg_*.npz"))
    saved = tmp_path / old.name
    shutil.copyfile(old, saved)
    consume = ["--faiss-writer", "--consume-only", "--embed-outdir", str(segments), *INDEXES]
    _ok(litkit(ws, *consume))

    path = ws / "indices" / "papers.faiss"
    index = faiss.read_index(str(path))
    index.add_with_ids(-index.reconstruct(1).reshape(1, -1), np.array([1], dtype="int64"))
    faiss.write_index(index, str(path))
    write_tar(tars / "b.tar", {"b.xml": jats(**dict(fields, paragraphs=["Replacement " * 40]))})
    _ok(litkit(ws, "--update", "--tar-dir", str(tars), *INDEXES))
    # Migrated databases can lack the recorded input for both revised and
    # unchanged papers. Hashed segments must still be verifiable.
    with sqlite3.connect(ws / "sqlite" / "litkit.sqlite3") as db:
        db.execute("UPDATE papers SET embedding_text=NULL")
    shutil.copyfile(saved, old)
    (segments / "producer_0.done").touch()
    # Supply an unrelated paper segment to exercise verification of all
    # outstanding revisions as the consumer reads it.
    extras = tmp_path / "other"
    extras.mkdir()
    write_tar(extras / "other.tar", {"other.xml": jats(title="Independent study")})
    _ok(_one_shard_producer(ws, extras, segments))
    failed = litkit(ws, *consume)
    assert failed.returncode != 0 and "--reconcile-only" in failed.stderr
    reopened = faiss.read_index(str(path))
    assert faiss.vector_to_array(reopened.id_map).tolist() == [2]
    with sqlite3.connect(ws / "sqlite" / "litkit.sqlite3") as db:
        assert db.execute("SELECT in_index FROM chunks WHERE ord=0").fetchone() == (0,)
    _ok(litkit(ws, "--faiss-writer", "--reconcile-only", *INDEXES))
    assert _vectors_match_text(ws) == {"papers": [], "chunks": []}


def _encoded(ws, *args):
    """Run the CLI and count the texts the fake embedders encode."""
    counting = """
import runpy, sys
from pathlib import Path
sys.path.insert(0, str(Path(sys.argv[1]).resolve().parents[1]))
import conftest
encode = conftest.FakeEmbedder.encode

def counted(self, texts, *args, **kwargs):
    print("ENCODED", len(texts), file=sys.stderr, flush=True)
    return encode(self, texts, *args, **kwargs)

conftest.FakeEmbedder.encode = counted
sys.argv = sys.argv[1:]
runpy.run_path(sys.argv[0], run_name="__main__")
"""
    env = dict(os.environ, LITKIT_WORKSPACE=str(ws), FAKE_EMBED_DIM=FAKE_DIM)
    proc = _ok(
        subprocess.run(
            [sys.executable, "-c", counting, str(RUNNER), *args],
            env=env,
            capture_output=True,
            text=True,
            timeout=120,
        )
    )
    return sum(
        int(line.split()[1]) for line in proc.stderr.splitlines() if line.startswith("ENCODED")
    )


@pytest.mark.parametrize("papers_index", ["flat", "hnsw"])
def test_writer_consuming_segments_keeps_its_own_unsaved_vectors(
    isolated_env, tmp_path, papers_index
):
    """A writer's new rows stay at in_index=0 until a throttled save covers their vectors.
    Ingesting segments in the same run must not mistake them for stale vectors, drop
    them and embed the papers again. Each new paper is embedded once with its 2 passages.
    The workspace has had a merge that revised its first paper, as any workspace that
    consumed segments may have."""
    import sqlite3

    ws = isolated_env
    tar_dir = tmp_path / "incoming"
    tar_dir.mkdir()
    items = list(CORPUS.items())
    key, fields = items[0]
    write_tar(tar_dir / "a.tar", {f"{key}/{fields['pmcid']}.nxml": jats(**fields)})
    indexes = ["--chunks-index", "flat", "--papers-index", papers_index]
    build = [
        "--faiss-writer",
        "--tar-dir",
        str(tar_dir),
        "--paper-batch",
        "1",
        "--chunk-batch",
        "1",
        *indexes,
    ]
    _ok(litkit(ws, "--rebuild", *build))
    with sqlite3.connect(ws / "sqlite" / "litkit.sqlite3") as db:
        db.execute("CREATE TABLE merged_paper_revisions (paper_id INTEGER PRIMARY KEY)")
        db.execute("INSERT INTO merged_paper_revisions SELECT id FROM papers")
    db.close()
    for n, (key, fields) in enumerate(items[1:]):
        write_tar(tar_dir / f"b{n}.tar", {f"{key}/{fields['pmcid']}.nxml": jats(**fields)})
    seg_dir = ws / "emb_segments"
    seg_dir.mkdir(exist_ok=True)
    consume = ["--consume-segments", "--embed-outdir", str(seg_dir)]
    assert _encoded(ws, "--update", *build, *consume) == 3 * (len(CORPUS) - 1)
    assert _vectors_match_text(ws) == {"papers": [], "chunks": []}


@pytest.mark.parametrize("how", ["removed", "emptied"])
def test_consumer_accepts_fewer_shards_after_the_consumed_directory_is_cleaned_up(
    isolated_env, tmp_path, how
):
    """Shard 1 of the first job never runs again, so only its receipt in the main database
    names its old directory."""
    ws = isolated_env
    seg_dir = ws / "emb_segments"
    tar_dir = tmp_path / "incoming"
    tar_dir.mkdir()
    members = [(f"{k}/{v['pmcid']}.nxml", jats(**v)) for k, v in CORPUS.items()]
    write_tar(tar_dir / "a.tar", dict([members[0]]))
    write_tar(tar_dir / "b.tar", dict([members[1]]))
    _ok(litkit(ws, "--faiss-writer", "--init-indices-only", *INDEXES))
    for shard in ("0", "1"):
        _ok(
            litkit(
                ws,
                "--embed-producer",
                "--build-only",
                "--shard-id",
                shard,
                "--num-shards",
                "2",
                "--embed-outdir",
                str(seg_dir),
                "--tar-dir",
                str(tar_dir),
            )
        )
    consume = ["--faiss-writer", "--consume-only", *INDEXES, "--embed-outdir", str(seg_dir)]
    _ok(litkit(ws, *consume, "--num-shards", "2"))
    shutil.rmtree(seg_dir)
    if how == "emptied":
        seg_dir.mkdir()
    write_tar(tar_dir / "c.tar", dict([members[2]]))
    _ok(_one_shard_producer(ws, tar_dir, seg_dir))
    _ok(litkit(ws, *consume, "--num-shards", "1"))
    assert faiss.read_index(str(ws / "indices" / "papers.faiss")).ntotal == len(CORPUS)
    assert _vectors_match_text(ws) == {"papers": [], "chunks": []}


def test_consumer_skips_unchanged_papers_after_the_archives_move(isolated_env, tars, tmp_path):
    """Moving the archives makes the producer embed every paper again under new member
    paths, with unchanged text. The HNSW paper index already holds those vectors: the
    consumer must neither add them twice nor rebuild the graph for them."""
    ws = isolated_env
    seg_dir = ws / "emb_segments"
    consume = [
        "--faiss-writer",
        "--num-shards",
        "1",
        "--consume-only",
        *INDEXES,
        "--embed-outdir",
        str(seg_dir),
    ]
    _ok(litkit(ws, "--faiss-writer", "--init-indices-only", *INDEXES))
    _ok(_one_shard_producer(ws, tars, seg_dir))
    _ok(litkit(ws, *consume))
    moved = tmp_path / "moved"
    tars.rename(moved)
    _ok(_one_shard_producer(ws, moved, seg_dir))
    assert list(seg_dir.glob("paper_seg_*.npz"))
    assert _counting(ws, "litkit.segments.ingest.copy_hnsw_without_ids", *consume) == 0
    assert faiss.read_index(str(ws / "indices" / "papers.faiss")).ntotal == len(CORPUS)
    assert _vectors_match_text(ws) == {"papers": [], "chunks": []}


FAKE_CH_RUN = """\
import os, subprocess, sys
if os.environ.get("CH_RUN_FORBIDDEN"):
    sys.exit("ch-run: the script should not have started the consumer")
args = sys.argv[1:]
sep = args.index("--")
opts, cmd = args[:sep], args[sep + 1 :]
binds = [opts[i + 1].split(":", 1)[::-1] for i, o in enumerate(opts) if o == "--bind"]
binds.sort(key=lambda b: -len(b[0]))

def host(a):
    for ctr, h in binds:
        if a == ctr or a.startswith(ctr + "/"):
            return h + a[len(ctr):]
    return a

assert cmd[0] == "litkit", cmd
env = dict(os.environ, LITKIT_WORKSPACE=dict(binds)["/workspace"], FAKE_EMBED_DIM="768")
sys.exit(subprocess.call([sys.executable, os.environ["FAKE_RUNNER"], *map(host, cmd[1:])], env=env))
"""


@pytest.fixture
def cluster_bin(tmp_path):
    d = tmp_path / "cluster_bin"
    d.mkdir()
    (d / "module").write_text("#!/bin/sh\nexit 0\n")
    # file(1) reports the architecture of a native ch-run binary.
    (d / "file").write_text('#!/bin/sh\necho "$2: ELF 64-bit LSB executable, $(uname -m)"\n')
    (d / "ch-run").write_text(f"#!{sys.executable}\n{FAKE_CH_RUN}")
    for p in d.iterdir():
        p.chmod(0o755)
    return d


def _resume(ws, cluster_bin, *args, **env):
    """Run the resume script against workspace ws. A consumer that waits for producer
    markers polls for 10 hours, so a run that outlasts the timeout is killed."""
    env = dict(
        os.environ,
        PATH=f"{cluster_bin}{os.pathsep}{os.environ['PATH']}",
        LITKIT_REPO=str(REPO),
        LITKIT_WORKSPACE=str(ws),
        FAKE_RUNNER=str(RUNNER),
        **env,
    )
    proc = subprocess.Popen(
        ["bash", str(REPO / "vector_resume_consumer.sbatch"), *args],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        start_new_session=True,
    )
    try:
        out, _ = proc.communicate(timeout=90)
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL)
        out, _ = proc.communicate()
        raise RuntimeError(f"resume script still running after 90 s:\n{out[-3000:]}") from None
    return proc.returncode, out


@pytest.fixture
def three_shard_build(isolated_env, tmp_path):
    """A 3-shard producer run, one tar and one paper per shard, whose producer_N.done
    markers are gone: a producer without local staging crashed after writing its
    segments, or the markers were removed by hand."""
    ws = isolated_env
    tars = tmp_path / "tars3"
    tars.mkdir()
    for key, v in CORPUS.items():
        write_tar(tars / f"{key}.tar", {f"{key}/{v['pmcid']}.nxml": jats(**v)})
    seg_dir = ws / "emb_segments"
    _ok(litkit(ws, "--faiss-writer", "--init-indices-only", *INDEXES))
    for shard_id in range(3):
        _ok(
            litkit(
                ws,
                "--embed-producer",
                "--build-only",
                "--shard-id",
                str(shard_id),
                "--num-shards",
                "3",
                "--embed-outdir",
                str(seg_dir),
                "--tar-dir",
                str(tars),
            )
        )
    shards = {p.name.split("_")[2] for p in seg_dir.glob("paper_seg_*.npz")}
    if shards != {"0", "1", "2"}:
        raise RuntimeError(f"expected one paper segment per shard, got shards {shards}")
    for marker in seg_dir.glob("producer_*.done"):
        marker.unlink()
    return ws


def _check_all_ingested(ws):
    seg_dir = ws / "emb_segments"
    n_papers = len(CORPUS)
    assert faiss.read_index(str(ws / "indices" / "papers.faiss")).ntotal == n_papers
    assert faiss.read_index(str(ws / "indices" / "chunks.faiss")).ntotal == 2 * n_papers
    # Segments and producer markers consumed; build_meta.json still says 3 shards.
    assert sorted(p.name for p in seg_dir.glob("*.npz*")) == []
    assert _markers(seg_dir) == []
    assert json.loads((seg_dir / "build_meta.json").read_text())["num_shards"] == 3


@pytest.mark.skipif(os.name == "nt", reason="runs a bash script")
@pytest.mark.parametrize(
    ("source", "args"),
    [
        ("build_meta", ["num_shards=3", "confirm=all"]),
        ("segment_names", ["confirm= 0, 1 2 ", "num_shards=3"]),
    ],
)
def test_resume_script_ingests_every_confirmed_shard_without_producer_markers(
    three_shard_build, cluster_bin, source, args
):
    """#40: the script started the consumer without the producer_N.done markers it waits
    for. With a producer crashed or its marker removed, the consumer polled for 10 hours
    and exited 0 with nothing ingested. Once the operator confirms the shards, the script
    writes their markers and the consumer ingests everything."""
    ws = three_shard_build
    meta = ws / "emb_segments" / "build_meta.json"
    # Left by earlier versions of the script; the consumer never read them.
    (ws / "emb_segments" / ".shard_00_complete").write_text("{}\n")
    if source == "segment_names":
        saved = meta.read_text()
        meta.unlink()
    rc, out = _resume(ws, cluster_bin, *args)
    assert rc == 0, out[-3000:]
    assert "[resume] Resuming 3 producer shard(s)" in out
    if source == "segment_names":
        meta.write_text(saved)  # the consumer doesn't recreate it
    _check_all_ingested(ws)
    assert not (ws / "emb_segments" / ".shard_00_complete").exists()


def _remove_shard_output(ws, shard_id):
    """What a producer leaves when it crashed before writing anything, or kept its
    output on node-local disk."""
    sqlite_dir = ws / "sqlite"
    gone = [
        *sqlite_dir.glob(f"litkit_shard_{shard_id:02d}.sqlite3*"),
        *sqlite_dir.glob(f"build_checkpoint_shard_{shard_id:02d}.json*"),
        *(ws / "emb_segments").glob(f"*_seg_{shard_id}_*"),
    ]
    if not any(p.name.endswith(".sqlite3") for p in gone):
        raise RuntimeError(
            f"no shard database for shard {shard_id}: {sorted(sqlite_dir.iterdir())}"
        )
    for path in gone:
        path.unlink()


def _suggested(out):
    """The arguments of the command the script's refusal tells the operator to run."""
    lines = [line for line in out.splitlines() if "sbatch vector_resume_consumer.sbatch " in line]
    if len(lines) != 1:
        raise RuntimeError(f"expected one suggested command:\n{out[-3000:]}")
    return lines[0].split("sbatch vector_resume_consumer.sbatch ", 1)[1].split()


@pytest.mark.skipif(os.name == "nt", reason="runs a bash script")
def test_resume_script_stops_until_the_operator_confirms_every_missing_shard(
    three_shard_build, cluster_bin
):
    """#40 review: a shard without a marker may have crashed before writing anything, or
    left only files from an earlier build. The script must not guess: it lists what each
    such shard left and stops until the operator confirms all of them."""
    ws = three_shard_build
    seg_dir = ws / "emb_segments"
    _remove_shard_output(ws, 1)
    for shard in (0, 2):  # these producers finished
        (seg_dir / f"producer_{shard}.done").write_text(f"shard_id={shard}\n")
    (seg_dir / "producer_0.done").unlink()  # and this marker was lost
    for args in ([], ["confirm=2"], ["confirm=0"]):
        rc, out = _resume(ws, cluster_bin, "num_shards=3", *args, CH_RUN_FORBIDDEN="1")
        assert rc == 1, out[-3000:]
        assert "sbatch vector_resume_consumer.sbatch confirm=" in out, out[-3000:]
        assert sorted(p.name for p in seg_dir.glob("producer_*.done")) == ["producer_2.done"]
        # #40 review: after a partial confirmation the report named only the rest, and
        # its suggested command was refused in turn.
        assert "producer shard(s) 0,1 have no completion marker" in out
        assert _suggested(out) == ["confirm=0,1", "num_shards=3"]
    assert "shard 1: nothing on shared storage" in out
    assert re.search(r"shard 0: shard database \(modified .*\), checkpoint", out), out[-3000:]
    # Control: the operator accepts that shard 1's archives are missing, by running the
    # suggested command.
    rc, out = _resume(ws, cluster_bin, *_suggested(out))
    assert rc == 0, out[-3000:]
    assert faiss.read_index(str(ws / "indices" / "papers.faiss")).ntotal == len(CORPUS) - 1


@pytest.mark.skipif(os.name == "nt", reason="runs a bash script")
def test_resume_script_rejects_a_shard_list_it_cannot_read(three_shard_build, cluster_bin):
    """A mistyped confirm= must not confirm anything."""
    ws = three_shard_build
    for confirmed in ("0,1,3", "0;1;2", "everything"):
        rc, out = _resume(
            ws, cluster_bin, "num_shards=3", f"confirm={confirmed}", CH_RUN_FORBIDDEN="1"
        )
        assert rc == 1, out[-3000:]
        assert "is not a shard id from 0 to 2" in out, out[-3000:]
        assert not list((ws / "emb_segments").glob("producer_*.done"))


@pytest.mark.skipif(os.name == "nt", reason="runs a bash script")
def test_resume_script_runs_without_a_segment_directory(three_shard_build, cluster_bin):
    """#40 review: with shard databases but no emb_segments directory, writing the first
    marker failed and the script exited before starting the consumer."""
    ws = three_shard_build
    shutil.rmtree(ws / "emb_segments")
    rc, out = _resume(ws, cluster_bin, "confirm=all", "num_shards=3")
    assert "No such file or directory" not in out, out[-3000:]
    assert "Wrote " in out and "=== Resume Consumer Starting ===" in out, out[-3000:]


@pytest.mark.skipif(os.name == "nt", reason="runs a bash script")
def test_resume_script_needs_the_shard_count(three_shard_build, cluster_bin):
    """#40 review: without build_meta.json the shard count was guessed from producer files.
    With shards 0 and 2 crashed before writing anything, the guess was 2, only shard 0 was
    reported, and confirming it dropped shard 2 unnamed. The operator now gives the count."""
    ws = three_shard_build
    _remove_shard_output(ws, 0)
    _remove_shard_output(ws, 2)
    (ws / "emb_segments" / "producer_1.done").write_text("shard_id=1\n")  # finished
    meta = ws / "emb_segments" / "build_meta.json"
    for present in (True, False):
        if not present:
            meta.unlink()
        for args in ([], ["confirm=all"], ["confirm=0"]):
            rc, out = _resume(ws, cluster_bin, *args, CH_RUN_FORBIDDEN="1")
            assert rc == 1, out[-3000:]
            assert "give the number of producer shards the job ran" in out, out[-3000:]
            assert "build_meta.json records 3" in out if present else "suggest 2" in out
    rc, out = _resume(ws, cluster_bin, "confirm=0", "num_shards=3", CH_RUN_FORBIDDEN="1")
    assert rc == 1, out[-3000:]
    assert "producer shard(s) 0,2 have no completion marker" in out
    assert _suggested(out) == ["confirm=0,2", "num_shards=3"]
    assert [p.name for p in (ws / "emb_segments").glob("producer_*.done")] == ["producer_1.done"]
    # Control: both crashed shards confirmed.
    rc, out = _resume(ws, cluster_bin, "confirm=0,2", "num_shards=3")
    assert rc == 0, out[-3000:]
    assert "[resume] Resuming 3 producer shard(s)" in out
    assert faiss.read_index(str(ws / "indices" / "papers.faiss")).ntotal == 1


@pytest.mark.skipif(os.name == "nt", reason="runs a bash script")
def test_resume_script_names_a_shard_beyond_a_stale_recorded_count(three_shard_build, cluster_bin):
    """#40 review: build_meta.json is written only by producer 0 and only when missing, so a
    job on a different node count can leave an earlier job's count. Trusting it, the script
    resumed 2 shards and dropped shard 2 unnamed. The operator's num_shards= wins."""
    ws = three_shard_build
    meta = ws / "emb_segments" / "build_meta.json"
    recorded = json.loads(meta.read_text())
    meta.write_text(json.dumps({**recorded, "num_shards": 2}))  # from an earlier job
    _remove_shard_output(ws, 0)
    _remove_shard_output(ws, 2)
    (ws / "emb_segments" / "producer_1.done").write_text("shard_id=1\n")
    rc, out = _resume(ws, cluster_bin, "num_shards=3", "confirm=0", CH_RUN_FORBIDDEN="1")
    assert rc == 1, out[-3000:]
    assert "producer shard(s) 0,2 have no completion marker" in out
    rc, out = _resume(ws, cluster_bin, *_suggested(out))
    assert rc == 0, out[-3000:]
    assert "build_meta.json records 2 shards; using num_shards=3" in out
    assert "[resume] Resuming 3 producer shard(s)" in out
    assert faiss.read_index(str(ws / "indices" / "papers.faiss")).ntotal == 1


@pytest.mark.skipif(os.name == "nt", reason="runs a bash script")
@pytest.mark.parametrize(
    ("args", "message"),
    [
        (["confirm=all"], "give the number of producer shards the job ran"),
        (["num_shards=0"], "is not a positive number"),
        (["num_shards=-h"], "is not a positive number"),
        (["num_shards=3", "confirm=-h"], "is not a shard id from 0 to 2"),
        (["num_shards=3", "confirm=--help"], "is not a shard id from 0 to 2"),
        (["num_shards=3", "confirm=-1,2"], "is not a shard id from 0 to 2"),
        (["num_shards=three"], "is not a positive number"),
        # #40 review: a typo this large looped over every id before it was refused.
        (["num_shards=100000000000"], "is above 10000"),
        (["all"], "unknown argument 'all'"),
        (["confirm=all", "--num-shards=3"], "unknown argument '--num-shards=3'"),
    ],
)
def test_resume_script_rejects_arguments_it_cannot_use(
    three_shard_build, cluster_bin, args, message
):
    """A wrong shard count or a mistyped argument must not start the consumer."""
    rc, out = _resume(three_shard_build, cluster_bin, *args, CH_RUN_FORBIDDEN="1")
    assert rc == 1, out[-3000:]
    assert message in out, out[-3000:]
    assert not list((three_shard_build / "emb_segments").glob("producer_*"))


@pytest.mark.skipif(os.name == "nt", reason="runs a bash script")
def test_resume_script_rejects_a_count_below_a_shard_with_files(three_shard_build, cluster_bin):
    """Without build_meta.json, num_shards may not cut off a shard that left files."""
    (three_shard_build / "emb_segments" / "build_meta.json").unlink()
    rc, out = _resume(three_shard_build, cluster_bin, "confirm=all", "num_shards=2")
    assert rc == 1, out[-3000:]
    assert "num_shards=2, but shard(s) 2 left files on shared storage" in out, out[-3000:]


@pytest.mark.skipif(os.name == "nt", reason="runs a bash script")
def test_resume_script_accepts_fewer_shards_than_an_earlier_completed_build(
    three_shard_build, cluster_bin, tmp_path
):
    """#40 review: build checkpoints stay after a successful build, so after a 3-shard
    build the script refused num_shards=2 for a later 2-shard job ("shard(s) 2 left files
    on shared storage") and offered no way forward."""
    ws = three_shard_build
    rc, out = _resume(ws, cluster_bin, "num_shards=3", "confirm=all")
    assert rc == 0, out[-3000:]
    assert (ws / "sqlite" / "build_checkpoint_shard_02.json").is_file()
    # A later job on 2 nodes: producer 0 adds a new paper, producer 1 crashes at once.
    tars = tmp_path / "tars_later"
    tars.mkdir()
    paper = dict(
        next(iter(CORPUS.values())), pmcid="PMC9999999", pmid="999999", title="Kinase signalling"
    )
    write_tar(tars / "later.tar", {"later/PMC9999999.nxml": jats(**paper)})
    _ok(
        litkit(
            ws,
            "--embed-producer",
            "--build-only",
            "--shard-id",
            "0",
            "--num-shards",
            "2",
            "--embed-outdir",
            str(ws / "emb_segments"),
            "--tar-dir",
            str(tars),
        )
    )
    (ws / "emb_segments" / "producer_0.done").write_text("shard_id=0\n")
    rc, out = _resume(ws, cluster_bin, "num_shards=2", CH_RUN_FORBIDDEN="1")
    assert rc == 1, out[-3000:]
    assert _suggested(out) == ["confirm=1", "num_shards=2"], out[-3000:]
    rc, out = _resume(ws, cluster_bin, *_suggested(out))
    assert rc == 0, out[-3000:]
    assert faiss.read_index(str(ws / "indices" / "papers.faiss")).ntotal == len(CORPUS) + 1


@pytest.mark.skipif(os.name == "nt", reason="runs a bash script and holds an fcntl lock")
def test_resume_script_waits_for_a_producer_that_is_still_running(three_shard_build, cluster_bin):
    """#40: the markers the script writes must not let the consumer merge while a producer
    is still running. Control: the consumer waits until the producer's shard lock is
    released, then ingests everything."""
    from litkit.db.sharding import producer_shard_lock

    ws = three_shard_build
    env = dict(
        os.environ,
        PATH=f"{cluster_bin}{os.pathsep}{os.environ['PATH']}",
        LITKIT_REPO=str(REPO),
        LITKIT_WORKSPACE=str(ws),
        FAKE_RUNNER=str(RUNNER),
    )
    papers = ws / "indices" / "papers.faiss"
    with producer_shard_lock(ws / "sqlite", 1):
        proc = subprocess.Popen(
            ["bash", str(REPO / "vector_resume_consumer.sbatch"), "num_shards=3", "confirm=all"],
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            start_new_session=True,
        )
        try:
            time.sleep(15)
            running = proc.poll() is None
            ntotal = faiss.read_index(str(papers)).ntotal
        except BaseException:
            os.killpg(proc.pid, signal.SIGKILL)
            raise
    try:
        out, _ = proc.communicate(timeout=120)
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL)
        out, _ = proc.communicate()
        raise RuntimeError(f"resume script still running:\n{out[-3000:]}") from None
    assert (running, ntotal) == (True, 0), out[-3000:]
    assert proc.returncode == 0, out[-3000:]
    _check_all_ingested(ws)


def test_consume_only_timeout_exits_nonzero(isolated_env):
    """#40: a consumer that timed out waiting for producers ingested nothing, but exited
    0, so the job looked successful."""
    ws = isolated_env
    _ok(litkit(ws, "--faiss-writer", "--init-indices-only", *INDEXES))
    patch = (
        "import runpy, sys\n"
        "import litkit.build as build\n"
        "consume = build.run_consume_only_mode\n"
        "build.run_consume_only_mode = lambda *a, **k: consume(*a, **k, timeout=0)\n"
        f"sys.argv = [{str(RUNNER)!r}, *sys.argv[1:]]\n"
        f"runpy.run_path({str(RUNNER)!r}, run_name='__main__')\n"
    )
    seg_dir = ws / "emb_segments"
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            patch,
            "--faiss-writer",
            "--consume-only",
            "--num-shards",
            "2",
            "--embed-outdir",
            str(seg_dir),
            *INDEXES,
        ],
        env=dict(os.environ, LITKIT_WORKSPACE=str(ws), FAKE_EMBED_DIM=FAKE_DIM),
        capture_output=True,
        text=True,
        timeout=120,
    )
    if "TIMEOUT waiting for producers" not in proc.stderr:
        raise RuntimeError(f"consumer didn't time out:\n{proc.stderr[-2000:]}")
    assert proc.returncode == 1


NO_IDS = dict(
    pmcid="",
    pmid="",
    title="Zebrafish fin regeneration",
    abstract="Zebrafish fins regrow after amputation.",
    paragraphs=[],
)


@pytest.mark.parametrize("paper_index", ["flat", "hnsw"])
def test_multi_node_job_on_workspace_from_before_doc_id_keeps_every_paper(
    isolated_env, tmp_path, paper_index
):
    """#10: a workspace built before 0.3.34, rebuilt by a multi-node job as
    vector_build_multi.sbatch runs it. With doc_id left NULL on the old rows, the merge
    matched none of them, the consumer quarantined their vectors and exited 0 with 1 of
    4 papers indexed, and the paper without PMCID or PMID got a second row."""
    ws = isolated_env
    tars = tmp_path / "tars"
    tars.mkdir()
    members = [(f"{k}/{v['pmcid']}.nxml", jats(**v)) for k, v in CORPUS.items()]
    members.append(("z/no_ids.nxml", jats(**NO_IDS)))
    write_tar(tars / "a.tar", dict(members[:2]))
    write_tar(tars / "b.tar", dict(members[2:]))
    indexes = ["--chunks-index", "flat", "--papers-index", paper_index]
    _ok(litkit(ws, "--build-only", "--faiss-writer", "--rebuild", "--tar-dir", str(tars), *indexes))
    downgrade_to_0_3_33(ws)

    seg_dir = ws / "emb_segments"
    _ok(litkit(ws, "--faiss-writer", "--init-indices-only", *indexes))
    for shard_id in range(NUM_SHARDS):
        _ok(_producer(ws, tars, shard_id))
    consumer = ["--faiss-writer", "--num-shards", str(NUM_SHARDS), "--embed-outdir", str(seg_dir)]
    _ok(litkit(ws, *consumer, "--consume-only", *indexes))

    with sqlite3.connect(ws / "sqlite" / "litkit.sqlite3") as conn:
        papers = {r[0] for r in conn.execute("SELECT id FROM papers")}
        chunks = {r[0] for r in conn.execute("SELECT id FROM chunks")}
    assert len(papers) == len(members)
    for name, ids in (("papers", papers), ("chunks", chunks)):
        index = faiss.read_index(str(ws / "indices" / f"{name}.faiss"))
        assert (index.ntotal, faiss_present_ids(index)) == (len(ids), ids)
