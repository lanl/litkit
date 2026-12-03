"""The test suite's own setup must not leave files behind."""

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_pytest_session_removes_its_hf_home(tmp_path):
    """pytest_configure's session HF_HOME is removed when the session ends.

    It used to stay behind, one empty litkit-test-hf-* directory per pytest run.
    """
    tmp = tmp_path / "tmp"
    tmp.mkdir()
    env = dict(os.environ, TMPDIR=str(tmp), TEMP=str(tmp), TMP=str(tmp))
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-q",
            "-p",
            "no:cacheprovider",
            "--collect-only",
            __file__,
        ],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert list(tmp.glob("litkit-test-hf-*")) == []
