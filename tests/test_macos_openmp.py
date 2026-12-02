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
def test_torch_and_faiss_run_in_one_process_without_scikit_learn(entry, order):
    """#16: on main, each case segfaults or aborts with OMP Error #15. litkit.cli set
    OMP_NUM_THREADS but not KMP_DUPLICATE_LIB_OK; litkit.index set neither."""
    try:
        proc = subprocess.run(
            [sys.executable, "-c", PROBE, entry, order],
            env=_env(),
            capture_output=True,
            text=True,
            timeout=120,
        )
    except subprocess.TimeoutExpired as e:
        raise RuntimeError(f"torch and faiss hung after importing {entry}") from e
    assert (proc.returncode, proc.stdout.strip()) == (0, "ok"), proc.stderr[-2000:]


@pytest.mark.parametrize("preset", [{}, dict(zip(OPENMP_VARS, ("keep", "4", "2"), strict=True))])
def test_openmp_defaults_are_set_on_macos_only_and_never_override(preset):
    code = f"import os, litkit; print(*(os.environ.get(v) for v in {OPENMP_VARS!r}))"
    proc = subprocess.run(
        [sys.executable, "-c", code],
        env=_env(**preset),
        capture_output=True,
        text=True,
        timeout=60,
        check=True,
    )
    defaults = ("TRUE", "1", "1") if sys.platform == "darwin" else (None, None, None)
    expected = [preset.get(v, d) for v, d in zip(OPENMP_VARS, defaults, strict=True)]
    assert proc.stdout.split() == [str(e) for e in expected]


# (OMP_NUM_THREADS, MKL_NUM_THREADS) -> whether torch or faiss runs more than one
# thread, either of which crashes a process that runs torch and then faiss. torch
# uses MKL_NUM_THREADS, then OMP_NUM_THREADS, each read with std::stoi; a value that
# isn't a positive number is ignored, and with neither set torch runs one thread per
# core. faiss uses OMP_NUM_THREADS as libomp reads it: comma-separated entries with
# spaces and tabs skipped, the first ASCII digits (0 raised to 1) and the rest digits
# or empty; anything else means one thread per core. litkit defaults both to 1.
MORE_THREADS = {
    (None, None): False,
    ("1", "1"): False,
    ("01", None): False,
    (" 1", None): False,
    ("1,4", None): False,
    ("0", "1"): False,  # libomp raises 0 to 1
    ("1\t", None): False,
    ("1,", None): False,
    ("1, 4", None): False,
    # faiss runs more than one thread; torch runs one
    ("8", None): True,
    ("2", "1"): True,
    ("4,2", "1"): True,
    ("auto", "1"): True,
    ("", "1"): True,
    ("+1", "1"): True,
    # libomp rejects other whitespace and any bad entry in the list
    ("1\n", None): True,
    ("1\r", None): True,
    ("\v1", None): True,
    ("1,a", None): True,
    ("1,+4", None): True,
    (",1", None): True,
    ("1 2", None): True,
    # torch runs more than one thread
    ("1", "8"): True,
    (None, "8"): True,
    (None, "4,2"): True,
    (None, " 2"): True,
    (None, "+2"): True,
    (None, "0" * 5000 + "2"): True,
    # MKL_NUM_THREADS values std::stoi reads as 1
    (None, "01"): False,
    (None, " 1"): False,
    (None, "+1"): False,
    (None, "1,4"): False,
    (None, "1.0"): False,
    # MKL_NUM_THREADS values torch ignores, falling back to OMP_NUM_THREADS=1
    (None, ""): False,
    (None, "0"): False,
    (None, "-1"): False,
    (None, "-2"): False,
    (None, "auto"): False,
    (None, "0x1"): False,
    (None, "4294967297"): False,
    (None, "99999999999"): False,
    (None, "9" * 5000): False,
    # torch reads OMP_NUM_THREADS="+1" as 1; libomp rejects it
    ("+1", "-1"): True,
    # neither sets a count, so both run one thread per core
    ("", "0"): True,
    ("auto", "auto"): True,
}


@pytest.mark.parametrize(
    ("omp", "mkl"),
    MORE_THREADS,
    ids=lambda v: None if v is None or len(v) < 20 else f"{len(v)} digits",
)
def test_macos_warns_when_torch_or_faiss_would_run_more_than_one_thread(omp, mkl):
    """#16: when the environment gives torch or faiss more than one thread, which litkit
    leaves alone, a CPU build on macOS segfaults with no message. Values that leave both
    at one thread are controls."""
    preset = {
        k: v for k, v in (("OMP_NUM_THREADS", omp), ("MKL_NUM_THREADS", mkl)) if v is not None
    }
    proc = subprocess.run(
        [sys.executable, "-c", "import litkit"],
        env=_env(**preset),
        capture_output=True,
        text=True,
        timeout=60,
        check=True,
    )
    warned = "RuntimeWarning: OMP_NUM_THREADS=" in proc.stderr
    assert warned == (sys.platform == "darwin" and MORE_THREADS[omp, mkl]), proc.stderr
