"""The operator's file-format requirement applies before loading embedding weights."""

import json

import pytest

from litkit.embeddings.hf_local import safe_weight_options


def test_safe_only_rejects_pickle_and_incomplete_shards(tmp_path, monkeypatch):
    (tmp_path / "pytorch_model.bin").write_bytes(b"fixture")
    monkeypatch.delenv("TRANSFORMERS_USE_SAFE_TENSORS", raising=False)
    assert safe_weight_options(tmp_path) == {}
    monkeypatch.setenv("TRANSFORMERS_USE_SAFE_TENSORS", "1")
    with pytest.raises(FileNotFoundError, match="safetensors"):
        safe_weight_options(tmp_path)
    index = tmp_path / "model.safetensors.index.json"
    for invalid in ("missing.safetensors", "pytorch_model.bin"):
        index.write_text(json.dumps({"metadata": {}, "weight_map": {"tensor": invalid}}))
        with pytest.raises(ValueError, match="shard index"):
            safe_weight_options(tmp_path)
    index.write_text(
        json.dumps({"metadata": {}, "weight_map": {"tensor": "weights-00001.safetensors"}})
    )
    import numpy as np
    from safetensors.numpy import save_file

    shard = tmp_path / "weights-00001.safetensors"
    save_file({"different_tensor": np.ones(1)}, shard)
    with pytest.raises(ValueError, match="shard index"):
        safe_weight_options(tmp_path)
    save_file({"tensor": np.ones(1)}, shard)
    assert safe_weight_options(tmp_path) == {"use_safetensors": True}


def test_worker_reports_model_load_errors_to_each_queued_batch(tmp_path, monkeypatch):
    import sys
    from queue import Queue
    from types import SimpleNamespace

    from litkit.embeddings.pool import EmbeddingPool

    monkeypatch.setenv("TRANSFORMERS_USE_SAFE_TENSORS", "1")
    monkeypatch.setitem(
        sys.modules, "sentence_transformers", SimpleNamespace(SentenceTransformer=None)
    )
    requests, results = Queue(), Queue()
    for index in range(2):
        requests.put((index, ["text"], 8))
    requests.put(None)
    EmbeddingPool._worker_main(0, "cpu", str(tmp_path), requests, results)
    for index in range(2):
        task, error, device = results.get_nowait()
        assert (task, device) == (index, "cpu")
        assert "safetensors" in str(error)


def test_pool_reports_exited_worker():
    from queue import Queue
    from types import SimpleNamespace
    from unittest.mock import Mock

    from litkit.embeddings.pool import EmbeddingPool

    pool = object.__new__(EmbeddingPool)
    pool._closed = False
    pool.devices = ["cpu"]
    pool.q_ins = [Queue()]
    pool.q_out = Queue()
    pool.workers = [SimpleNamespace(exitcode=9)]
    pool.close = Mock()
    with pytest.raises(RuntimeError, match="worker 0 exited with code 9"):
        pool.encode(["sample"])
    pool.close.assert_called_once_with(force=True)
