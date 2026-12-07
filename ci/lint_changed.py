"""Run the locked linters on Python files changed between a base revision and HEAD."""

import os
import subprocess
import sys
from itertools import batched
from pathlib import Path


def main(base: str) -> None:
    names = subprocess.check_output(
        [
            "git",
            "diff",
            "--no-renames",
            "--diff-filter=AMT",
            "--name-only",
            "-z",
            base,
            "HEAD",
            "--",
            "*.py",
            "*.pyi",
        ]
    )
    files = [Path(os.fsdecode(name)) for name in names.split(b"\0") if name]
    paths = [f"./{path}" for path in files if path.is_file() and not path.is_symlink()]
    # Keep the command line within Windows' limit even on a large PR.
    for batch in batched(paths, 32):
        subprocess.run(
            [sys.executable, "-m", "ruff", "check", "--no-fix", "--", *batch], check=True
        )
        subprocess.run([sys.executable, "-m", "black", "--check", "--", *batch], check=True)


if __name__ == "__main__":
    main(sys.argv[1])
