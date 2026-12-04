"""macOS OpenMP runtimes: torch, faiss-cpu and scikit-learn each bundle libomp (#16).

litkit loads torch and faiss in one process for every build and query. Two OpenMP
runtimes in one process abort it ("OMP: Error #15") unless KMP_DUPLICATE_LIB_OK is
set, and then segfault or hang unless OpenMP runs one thread. litkit used to survive
only because importing sentence-transformers imports scikit-learn, which sets
KMP_DUPLICATE_LIB_OK.
"""

import importlib.util
import os
import subprocess
import sys

import pytest

OPENMP_VARS = ("KMP_DUPLICATE_LIB_OK", "OMP_NUM_THREADS", "MKL_NUM_THREADS")

# Imports an entry module with scikit-learn blocked, then runs torch and faiss in
# the given order and again.
PROBE = """\
import importlib, sys

class NoSklearn:
    def find_spec(self, name, path=None, target=None):
        if name == "sklearn" or name.startswith("sklearn."):
            raise ImportError("scikit-learn is blocked in this test")

sys.meta_path.insert(0, NoSklearn())
importlib.import_module(sys.argv[1])
import numpy as np

def run_torch():
    import torch
    x = torch.randn(512, 512)
    for _ in range(20):
        x = torch.tanh(x @ x / 512)

def run_faiss():
    import faiss
    index = faiss.IndexFlatIP(64)
    index.add(np.random.rand(2000, 64).astype("float32"))
    index.search(np.random.rand(200, 64).astype("float32"), 5)

first = (run_torch, run_faiss) if sys.argv[2] == "torch-first" else (run_faiss, run_torch)
for step in first + first:
    step()
assert "sklearn" not in sys.modules
print("ok")
"""


def _env(**extra):
    # PYTHONWARNINGS from the developer's shell could hide or raise the warning.
    env = {k: v for k, v in os.environ.items() if k not in OPENMP_VARS + ("PYTHONWARNINGS",)}
    env.update(extra)
    return env


@pytest.mark.skipif(sys.platform != "darwin", reason="the Linux wheels share GNU libgomp")
@pytest.mark.skipif(importlib.util.find_spec("torch") is None, reason="needs torch")
@pytest.mark.parametrize("order", ["torch-first", "faiss-first"])
# The litkit command imports litkit.cli (as python -m litkit does); a library user
# might import litkit.index alone.
@pytest.mark.parametrize("entry", ["litkit.cli", "litkit.index"])
@pytest.mark.parametrize("threads", [None, "4"])
def test_torch_and_faiss_run_in_one_process_without_scikit_learn(entry, order, threads):
    """#16: on main, each case segfaults or aborts with OMP Error #15. litkit.cli set
    OMP_NUM_THREADS but not KMP_DUPLICATE_LIB_OK; litkit.index set neither."""
    try:
        proc = subprocess.run(
            [sys.executable, "-c", PROBE, entry, order],
            env=_env(**({"OMP_NUM_THREADS": threads, "MKL_NUM_THREADS": threads} if threads else {})),
            capture_output=True,
            text=True,
            timeout=120,
        )
    except subprocess.TimeoutExpired as e:
        raise RuntimeError(f"torch and faiss hung after importing {entry}") from e
    assert (proc.returncode, proc.stdout.strip()) == (0, "ok"), proc.stderr[-2000:]


@pytest.mark.parametrize("preset", [{}, dict(zip(OPENMP_VARS, ("keep", "4", "2"), strict=True))])
def test_macos_pins_thread_counts_before_native_imports(preset):
    code = f"import os, litkit; print(*(os.environ.get(v) for v in {OPENMP_VARS!r}))"
    proc = subprocess.run(
        [sys.executable, "-c", code],
        env=_env(**preset),
        capture_output=True,
        text=True,
        timeout=60,
        check=True,
    )
    if sys.platform == "darwin":
        expected = [preset.get("KMP_DUPLICATE_LIB_OK", "TRUE"), "1", "1"]
    else:
        expected = [str(preset.get(v)) for v in OPENMP_VARS]
    assert proc.stdout.split() == expected


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS wheels bundle separate runtimes")
@pytest.mark.parametrize(
    ("module", "getter"), [("faiss", "omp_get_max_threads"), ("torch", "get_num_threads")]
)
def test_litkit_caps_an_already_initialized_runtime(module, getter):
    if importlib.util.find_spec(module) is None:
        pytest.skip(f"{module} is unavailable")
    code = f"import {module}; print({module}.{getter}()); import litkit; print({module}.{getter}())"
    result = subprocess.run(
        [sys.executable, "-c", code],
        env=_env(OMP_NUM_THREADS="4", MKL_NUM_THREADS="4", KMP_DUPLICATE_LIB_OK="TRUE"),
        capture_output=True, text=True, timeout=60, check=True,
    )
    assert result.stdout.split() == ["4", "1"]
