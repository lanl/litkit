"""Build and reopen a CPU index with the installed CLI and offline transformer weights."""

import os
import platform
import subprocess
import sys
from importlib.metadata import requires
from pathlib import Path

import pytest
from packaging.requirements import Requirement

from conftest import jats, write_tar


@pytest.mark.parametrize(
    ("system", "machine"), [("win32", "AMD64"), ("darwin", "arm64"), ("linux", "x86_64")]
)
def test_cpu_wheel_requires_torch_for_specter2_weights(system, machine):
    requirements = map(Requirement, requires("chatty-litkit"))
    environment = {"sys_platform": system, "platform_machine": machine}
    (torch_requirement,) = [
        req
        for req in requirements
        if req.name == "torch" and (req.marker is None or req.marker.evaluate(environment))
    ]
    assert "2.5.1" not in torch_requirement.specifier


@pytest.mark.parametrize(
    ("system", "machine"),
    [("win32", "AMD64"), ("darwin", "arm64"), ("linux", "x86_64"), ("linux", "aarch64")],
)
@pytest.mark.parametrize("python", ["3.12", "3.13", "3.14"])
def test_each_python_gets_one_numpy_faiss_and_lxml(system, machine, python):
    environment = {
        "sys_platform": system,
        "platform_machine": machine,
        "python_version": python,
        "python_full_version": f"{python}.0",
    }
    applicable = {}
    for req in map(Requirement, requires("chatty-litkit")):
        if req.marker is None or req.marker.evaluate(environment):
            applicable.setdefault(req.name, []).append(req.specifier)
    for name in ("numpy", "faiss-cpu", "lxml"):
        assert len(applicable[name]) == 1, (name, applicable[name])
    # Python 3.12 keeps the releases the cluster and Windows were validated on.
    (numpy,) = applicable["numpy"]
    (faiss,) = applicable["faiss-cpu"]
    assert numpy.contains("1.26.4") == (python == "3.12")
    assert faiss.contains("1.8.0") == (python == "3.12")


@pytest.mark.slow
def test_installed_cpu_build_and_search(tmp_path):
    cluster_platform = sys.platform == "linux" and platform.machine() == "aarch64"
    if cluster_platform:
        pytest.importorskip("torch")  # The ARM64 container supplies its own torch.
    import torch
    from transformers import BertConfig, BertModel, BertTokenizerFast

    from litkit.embeddings.sbert_mpnet import SBERT_ID
    from litkit.embeddings.specter2 import SPECTER2_ID

    if os.name == "nt" or (sys.platform == "linux" and platform.machine() == "x86_64"):
        assert torch.version.cuda is None, "the locked CPU install must use the CPU wheel"

    # Both production loaders use local Hugging Face snapshots. Tiny weights
    # exercise their CPU kernels, NumPy conversions and FAISS without a download.
    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "lunar", "rock", "basalt"]
    vocab_file = tmp_path / "vocab.txt"
    vocab_file.write_text("\n".join(vocab) + "\n", encoding="utf-8")
    tokenizer = BertTokenizerFast(vocab_file=str(vocab_file))
    torch.manual_seed(0)
    model = BertModel(
        BertConfig(
            vocab_size=len(vocab),
            hidden_size=16,
            num_hidden_layers=1,
            num_attention_heads=2,
            intermediate_size=32,
        )
    )
    for model_id in (SPECTER2_ID, SBERT_ID):
        snapshot = (
            tmp_path
            / "hf"
            / "hub"
            / f"models--{model_id.replace('/', '--')}"
            / "snapshots"
            / "tiny"
        )
        # Distributed SPECTER2 weights use pytorch_model.bin. MPNet has safetensors.
        # The Linux container supplies its own converted SPECTER2 safetensors.
        use_bin_weights = model_id == SPECTER2_ID and not cluster_platform
        model.save_pretrained(snapshot, safe_serialization=not use_bin_weights)
        tokenizer.save_pretrained(snapshot)

    corpus = tmp_path / "input articles"
    corpus.mkdir()
    passage = "The lunar rock contained basalt with a distinctive β-phase beneath the surface."
    article = jats(
        pmcid="PMC101", title="Lunar rock", abstract="A basalt sample.", paragraphs=[passage]
    )
    write_tar(corpus / "sample.tar", {"sample.nxml": article})

    workspace = tmp_path / "文献 index with spaces"
    env = dict(
        os.environ,
        LITKIT_WORKSPACE=str(workspace),
        HF_HOME=str(tmp_path / "hf"),
        LITKIT_FORCE_DEVICE="cpu",
    )
    if os.name == "nt":
        # Exercise ordinary Windows pipes even if the runner enabled Python's UTF-8 mode.
        env.pop("PYTHONIOENCODING", None)
        env["PYTHONUTF8"] = "0"
    cli = Path(sys.executable).with_name("litkit.exe" if os.name == "nt" else "litkit")

    def run(*args):
        result = subprocess.run(
            [cli, *args], cwd=tmp_path, env=env, capture_output=True, timeout=120
        )
        assert result.returncode == 0, result.stderr.decode("utf-8", errors="backslashreplace")
        return result

    build = run(
        "--build-only", "--faiss-writer", "--tar-dir", str(corpus), "--chunks-index", "flat"
    )
    assert b"[summary] papers: db=1 in_index=1 faiss_ntotal=1" in build.stderr
    assert b"[faiss] chunks: FLAT" in build.stderr
    output = run("--no-llm", "lunar rock basalt").stdout.decode("utf-8")
    assert "PMC101" in output and passage in output

    # Reopen the exported vectors on CPU with a new workspace and a relocated corpus.
    # Moving the model refs afterwards proves normal search uses the released revisions.
    release, restored = tmp_path / "release", tmp_path / "receiver" / "workspace"
    original_queries = [
        run("search-passages", q, "--mode", "semantic", "--json").stdout
        for q in ("lunar rock", "basalt")
    ]
    run("export-vectors", str(release))
    moved = tmp_path / "receiver" / "archives"
    moved.parent.mkdir()
    corpus.rename(moved)
    run("rebuild-from-vectors", str(release), "--sources", str(moved), "--workspace", str(restored))
    for repo in (tmp_path / "hf" / "hub").iterdir():
        if (repo / "snapshots").is_dir():
            (repo / "refs").mkdir(exist_ok=True)
            (repo / "refs" / "main").write_text("unavailable-revision")
    for q, original in zip(("lunar rock", "basalt"), original_queries, strict=True):
        assert (
            run(
                "search-passages", q, "--mode", "semantic", "--json", "--workspace", str(restored)
            ).stdout
            == original
        )
