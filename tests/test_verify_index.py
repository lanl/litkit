"""Tests for scripts/verify_index.py, the read-only workspace integrity check."""

import json
import sqlite3
import subprocess
import sys
from pathlib import Path

import faiss
import numpy as np
import pytest

from litkit.db.schema import SCHEMA

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "verify_index.py"
DIM = 8


def build_workspace(root: Path, *, defects: bool) -> Path:
    """Write a six-paper workspace; with defects, plant one of each problem the script reports."""
    (root / "sqlite").mkdir(parents=True)
    (root / "indices").mkdir()
    conn = sqlite3.connect(root / "sqlite" / "litkit.sqlite3")
    conn.executescript(SCHEMA)
    for pid in range(1, 7):
        doi = "10.1/shared" if defects and pid in (4, 5) else f"10.1/p{pid}"
        conn.execute(
            "INSERT INTO papers(id, doc_id, pmcid, pmid, title, doi, in_index) VALUES (?,?,?,?,?,?,1)",
            (pid, f"PMC{pid}", f"PMC{pid}", str(1000 + pid), f"Paper {pid}", doi),
        )
        for ordinal in range(5):
            conn.execute(
                "INSERT INTO chunks(paper_id, ord, text, in_index) VALUES (?,?,?,1)",
                (pid, ordinal, f"text {pid}-{ordinal}"),
            )
    if defects:
        conn.execute(
            "INSERT INTO chunks(paper_id, ord, text, in_index) VALUES (1, 0, 'second copy', 0)"
        )
        conn.execute(
            "INSERT INTO chunks(paper_id, ord, text, in_index) VALUES (50, 0, 'no paper', 0)"
        )
        conn.execute("CREATE TABLE obsolete_chunk_vectors (id INTEGER PRIMARY KEY)")
        conn.execute("INSERT INTO obsolete_chunk_vectors VALUES (7)")
    conn.commit()
    chunk_ids = np.array(
        [row[0] for row in conn.execute("SELECT id FROM chunks WHERE in_index=1")], dtype=np.int64
    )
    conn.close()

    rng = np.random.default_rng(0)
    # Defects: paper 2 has two vectors, paper 3 has none, vector 99 has no paper.
    paper_ids = np.array([1, 2, 2, 4, 5, 6, 99] if defects else range(1, 7), dtype=np.int64)
    papers = faiss.IndexIDMap2(faiss.IndexHNSWFlat(DIM, 8))
    papers.add_with_ids(rng.random((paper_ids.size, DIM), dtype=np.float32), paper_ids)
    faiss.write_index(papers, str(root / "indices" / "papers.faiss"))

    if defects:
        chunk_ids = np.concatenate([chunk_ids, [5, 5]])  # chunk 5 has three vectors
    chunks = faiss.IndexIDMap2(faiss.IndexFlatIP(DIM))
    chunks.add_with_ids(rng.random((chunk_ids.size, DIM), dtype=np.float32), chunk_ids)
    faiss.write_index(chunks, str(root / "indices" / "chunks.faiss"))
    return root


def run(*args: object) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(SCRIPT), *map(str, args)], capture_output=True, text=True, check=False
    )


def test_clean_workspace_passes(tmp_path):
    result = run(build_workspace(tmp_path / "ws", defects=False), "--json")
    report = json.loads(result.stdout)
    assert result.returncode == 0, result.stderr
    assert report["problems"] == []
    assert report["papers"]["vectors"] == report["papers"]["database_rows"] == 6
    assert report["chunks"]["vectors"] == report["chunks"]["database_rows"] == 30


def test_every_planted_defect_is_reported(tmp_path):
    result = run(build_workspace(tmp_path / "ws", defects=True), "--json")
    report = json.loads(result.stdout)
    assert result.returncode == 1, result.stderr
    papers, chunks, db = report["papers"], report["chunks"], report["database"]
    assert (papers["duplicate_vector_id_sample"], papers["orphan_vector_sample"]) == ([2], [99])
    assert papers["indexed_rows_without_vector_sample"] == [3]
    assert papers["duplicate_examples"][0]["pmcid"] == "PMC2"
    assert (chunks["duplicate_vector_id_sample"], chunks["extra_vectors_from_duplicates"]) == (
        [5],
        2,
    )
    assert chunks["duplicate_examples"][0]["pmcid"] == "PMC1"
    assert db["duplicate_chunk_sample"] == [{"paper_id": 1, "ord": 0, "copies": 2}]
    assert db["orphan_chunks"] == 1
    assert db["dois_shared_by_several_papers"] == 1
    assert db["obsolete_chunk_vectors_pending"] == 1


def test_skip_chunks_checks_papers_only(tmp_path):
    workspace = build_workspace(tmp_path / "ws", defects=True)
    (workspace / "indices" / "chunks.faiss").unlink()
    report = json.loads(run(workspace, "--skip-chunks", "--json").stdout)
    assert "chunks" not in report
    assert "duplicate_chunk_positions" not in report["database"]
    assert report["papers"]["duplicate_vector_ids"] == 1


def test_check_leaves_the_workspace_unchanged(tmp_path):
    workspace = build_workspace(tmp_path / "ws", defects=True)
    before = {p: p.read_bytes() for p in workspace.rglob("*") if p.is_file()}
    run(workspace, "--json")
    assert {p: p.read_bytes() for p in workspace.rglob("*") if p.is_file()} == before


@pytest.mark.parametrize("missing", ["sqlite/litkit.sqlite3", "indices/papers.faiss"])
def test_missing_file_exits_2(tmp_path, missing):
    workspace = build_workspace(tmp_path / "ws", defects=False)
    (workspace / missing).unlink()
    result = run(workspace)
    assert result.returncode == 2
    assert missing.split("/")[-1] in result.stderr
