import subprocess
import sys
from pathlib import Path


def test_changed_file_lint(tmp_path):
    script = Path(__file__).resolve().parents[1] / "ci" / "lint_changed.py"

    def git(*args):
        return subprocess.run(
            ["git", "-c", "user.name=Test", "-c", "user.email=test@example.org", *args],
            cwd=tmp_path,
            check=True,
            capture_output=True,
        )

    def commit():
        git("add", "-A")
        git("-c", "commit.gpgsign=false", "commit", "-qm", "snapshot")

    def lint():
        return subprocess.run(
            [sys.executable, script, "HEAD^"], cwd=tmp_path, capture_output=True, text=True
        )

    git("init", "-q")
    (tmp_path / "legacy.py").write_text("import sys\n")
    (tmp_path / "old.py").write_text("x = 1\n")
    commit()
    (tmp_path / "README.md").touch()
    commit()
    assert lint().returncode == 0

    # Git for Windows can materialize a committed symlink as its target text.
    git("config", "core.symlinks", "false")
    (tmp_path / "alias.py").write_bytes(b"legacy.py")
    blob = git("hash-object", "-w", "alias.py").stdout.decode().strip()
    git("update-index", "--add", "--cacheinfo", f"120000,{blob},alias.py")
    commit()
    assert lint().returncode == 0

    renamed = tmp_path / "-new name.pyi"
    (tmp_path / "old.py").rename(renamed)
    renamed.write_text("import sys\n")
    commit()
    result = lint()
    assert result.returncode != 0 and "F401" in result.stdout
    assert renamed.read_text() == "import sys\n"

    renamed.write_text("x=1\n")
    commit()
    result = lint()
    assert result.returncode != 0 and "would reformat" in result.stderr
    assert renamed.read_text() == "x=1\n"

    renamed.write_text("x = 1\n")
    commit()
    assert lint().returncode == 0
