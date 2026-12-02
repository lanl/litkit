"""Multi-node builds end to end: producers write shard databases and embedding
segments, then a consumer merges and indexes them.

Runs the real CLI in subprocesses with the fake embedders of run_litkit_fake.py.
"""

import os
import subprocess
import sys
from pathlib import Path

import faiss
import pytest

from conftest import CORPUS, jats, write_tar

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
