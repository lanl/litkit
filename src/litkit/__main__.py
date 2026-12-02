# src/litkit/__main__.py
"""LitKit entry point.

The macOS OpenMP settings (KMP_DUPLICATE_LIB_OK, OMP_NUM_THREADS) are set in
litkit/__init__.py, which runs before this module.
"""
from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
