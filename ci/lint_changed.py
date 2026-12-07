"""Run the locked linters on Python files changed between a base revision and HEAD."""

import os
import subprocess
import sys
from itertools import batched


def main(base: str) -> None:
    changes = subprocess.check_output(
        [
            "git",
            "diff",
            "--no-renames",
            "--diff-filter=AMT",
            "--raw",
            "-z",
            base,
            "HEAD",
            "--",
            "*.py",
            "*.pyi",
        ]
    )
    # With renames disabled each raw record has one header and one path.
    # Use Git's destination mode: a Windows checkout can store a symlink as text.
    paths = [
        f"./{os.fsdecode(name)}"
        for header, name in batched(changes.split(b"\0")[:-1], 2)
        if header.split()[1] in (b"100644", b"100755")
    ]
    # Keep the command line within Windows' limit even on a large PR.
    for batch in batched(paths, 32):
        subprocess.run(
            [sys.executable, "-m", "ruff", "check", "--no-fix", "--", *batch], check=True
        )
        subprocess.run([sys.executable, "-m", "black", "--check", "--", *batch], check=True)


if __name__ == "__main__":
    main(sys.argv[1])
