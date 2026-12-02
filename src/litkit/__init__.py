# src/litkit/__init__.py
"""litkit package initialization"""

from __future__ import annotations

import os as _os
import sys as _sys

# macOS: torch, faiss-cpu and scikit-learn each bundle their own libomp. A process
# that initializes two copies aborts with "OMP: Error #15" unless
# KMP_DUPLICATE_LIB_OK is set, and with two copies, a process that runs torch and
# then faiss segfaults or hangs when either runs more than one thread. Both are loaded
# for every build and query, so set these before anything imports torch or faiss.
# The package __init__ runs first for the litkit command, python -m litkit and
# library imports alike (#16). Defaults only: a value set in the environment wins,
# with a warning, since a CPU build then segfaults without a message.
# FAISS reads OMP_NUM_THREADS, not FAISS_NUM_THREADS.
if _sys.platform == "darwin":
    import re as _re

    def _torch_count(var: str) -> int:
        # torch parses with std::stoi: leading whitespace, an optional sign, then
        # digits, ignoring the rest ("1,4" and "1.0" are 1). Zero, a negative count,
        # no digits ("", "auto", "0x1" is 0) or a count std::stoi can't hold mean
        # the variable is ignored.
        match = _re.match(r"[ \t\n\v\f\r]*([+-]?)([0-9]+)", _os.environ.get(var, ""))
        digits = match[2].lstrip("0") if match else ""
        if match is None or match[1] == "-" or not digits or len(digits) > 10:
            return 0
        return int(digits) if int(digits) < 2**31 else 0

    def _faiss_one_thread(value: str) -> bool:
        # libomp skips spaces and tabs around each comma-separated entry and rejects
        # the whole list, running one thread per core, unless the first entry is
        # ASCII digits and the others are digits or empty. The first entry is the
        # outermost level, and 0 is raised to 1: "1,4", " 01 ", "0" and "1," run one
        # thread; "", "auto", "+1", "1\n" and "1,a" run one per core.
        first, *rest = (entry.strip(" \t") for entry in value.split(","))
        digits = all(e.isascii() and e.isdigit() for e in [first, *filter(None, rest)])
        return digits and first.lstrip("0") in ("", "1")

    _os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    _os.environ.setdefault("OMP_NUM_THREADS", "1")
    _os.environ.setdefault("MKL_NUM_THREADS", "1")
    # torch uses MKL_NUM_THREADS when it sets a count, else OMP_NUM_THREADS, else one
    # thread per core. faiss uses OMP_NUM_THREADS.
    _torch = _torch_count("MKL_NUM_THREADS") or _torch_count("OMP_NUM_THREADS")
    if _torch != 1 or not _faiss_one_thread(_os.environ["OMP_NUM_THREADS"]):
        import warnings as _warnings

        _warnings.warn(
            f"OMP_NUM_THREADS={_os.environ['OMP_NUM_THREADS']!r} and "
            f"MKL_NUM_THREADS={_os.environ['MKL_NUM_THREADS']!r} let torch or faiss "
            "run more than one thread. On macOS, torch and faiss-cpu each load their "
            "own OpenMP runtime, and a process that runs both on the CPU then "
            "segfaults or hangs (litkit #16). Set both to 1 or unset them.",
            RuntimeWarning,
            stacklevel=2,
        )

import logging
from importlib.metadata import PackageNotFoundError, version

from .core.types import Chunk, Document  # dataclasses

# Be quiet by default; let host app configure handlers.
logging.getLogger(__name__).addHandler(logging.NullHandler())


# Single source of truth: version comes from package metadata.
try:

    __version__ = version("litkit")
except PackageNotFoundError:
    __version__ = "0+unknown"


__all__ = [
    "__version__",
    "Document",
    "Chunk",
]
