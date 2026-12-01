"""Tests for building from a working tree with stale build artifacts."""

from __future__ import annotations

import shutil
import subprocess
import sys
import zipfile
from pathlib import Path


def test_wheel_excludes_stale_build_files(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[2]
    source = tmp_path / "source"
    source.mkdir()
    for name in ("pyproject.toml", "README.md", "LICENSE", "setup.py"):
        if (root / name).exists():
            shutil.copy2(root / name, source / name)
    shutil.copytree(root / "python" / "phca", source / "python" / "phca")
    stale = source / "build" / "lib" / "phca" / "monitoring" / "sentinel.py"
    stale.parent.mkdir(parents=True)
    stale.write_text("STALE = True\n")
    wheel_dir = tmp_path / "wheels"
    subprocess.run(
        [sys.executable, "-m", "pip", "wheel", str(source), "--no-deps",
         "--no-build-isolation", "-w", str(wheel_dir)],
        check=True, capture_output=True, text=True,
    )
    wheel_path = next(wheel_dir.glob("*.whl"))
    with zipfile.ZipFile(wheel_path) as wheel:
        assert "phca/monitoring/sentinel.py" not in wheel.namelist()
    assert stale.read_text() == "STALE = True\n"
