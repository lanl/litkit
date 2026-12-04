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
# library imports alike. Pin both counts even if the launching shell requested
# more threads: that can crash after a successful writer summary (#53).
if _sys.platform == "darwin":
    _os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    _os.environ["OMP_NUM_THREADS"] = "1"
    _os.environ["MKL_NUM_THREADS"] = "1"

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
