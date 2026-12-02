"""Packaging tests: wheel contents must not depend on stale local build output."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SOURCE_FILES = ("pyproject.toml", "README.md", "LICENSE", "setup.py")

pytest.importorskip("setuptools")


def _copy_source(destination: Path) -> None:
    destination.mkdir()
    for name in SOURCE_FILES:
        if (ROOT / name).exists():
            shutil.copy2(ROOT / name, destination / name)
    shutil.copytree(
        ROOT / "python" / "phca",
        destination / "python" / "phca",
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
    )


def _build_wheel(source: Path, out_dir: Path) -> Path:
    out_dir.mkdir()
    script = (
        "import os, sys\n"
        "os.chdir(sys.argv[1])\n"
        "from setuptools import build_meta\n"
        "print(build_meta.build_wheel(sys.argv[2]))\n"
    )
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    proc = subprocess.run(
        [sys.executable, "-c", script, str(source), str(out_dir)],
        capture_output=True, text=True, env=env, check=False,
    )
    assert proc.returncode == 0, proc.stderr[-2000:]
    return out_dir / proc.stdout.strip().splitlines()[-1]


def _expected_modules() -> set[str]:
    package = ROOT / "python"
    return {
        path.relative_to(package).as_posix()
        for path in (package / "phca").rglob("*.py")
        if "tests" not in path.relative_to(package).parts
    }


def test_wheel_ignores_stale_build_directory(tmp_path: Path) -> None:
    source = tmp_path / "source"
    _copy_source(source)
    stale = source / "build" / "lib" / "phca" / "monitoring" / "sentinel.py"
    stale.parent.mkdir(parents=True)
    stale.write_text("STALE = True\n")
    stale_test = source / "build" / "lib" / "phca" / "core" / "tests" / "test_old.py"
    stale_test.parent.mkdir(parents=True)
    stale_test.write_text("STALE = True\n")

    wheel_path = _build_wheel(source, tmp_path / "dist")
    with zipfile.ZipFile(wheel_path) as wheel:
        modules = {name for name in wheel.namelist() if name.endswith(".py")}

    assert modules == _expected_modules()
    assert stale.read_text() == "STALE = True\n", "the build must not modify the source tree"


def test_wheel_ignores_stale_egg_info_manifest(tmp_path: Path) -> None:
    """A leftover SOURCES.txt listing test files must not pull them into the wheel."""
    source = tmp_path / "source"
    _copy_source(source)
    tests_dir = source / "python" / "phca" / "core" / "tests"
    tests_dir.mkdir(exist_ok=True)
    (tests_dir / "__init__.py").write_text("")
    (tests_dir / "test_stale_manifest.py").write_text("STALE = True\n")
    egg_info = source / "python" / "phca.egg-info"
    egg_info.mkdir()
    (egg_info / "SOURCES.txt").write_text(
        "pyproject.toml\n"
        "python/phca/__init__.py\n"
        "python/phca/core/tests/__init__.py\n"
        "python/phca/core/tests/test_stale_manifest.py\n"
    )

    wheel_path = _build_wheel(source, tmp_path / "dist")
    with zipfile.ZipFile(wheel_path) as wheel:
        names = wheel.namelist()

    assert not [name for name in names if "/tests/" in name]


def test_wheel_metadata_declares_license_and_runtime_dependency(tmp_path: Path) -> None:
    source = tmp_path / "source"
    _copy_source(source)
    wheel_path = _build_wheel(source, tmp_path / "dist")
    with zipfile.ZipFile(wheel_path) as wheel:
        names = wheel.namelist()
        metadata_name = next(name for name in names if name.endswith(".dist-info/METADATA"))
        metadata = wheel.read(metadata_name).decode("utf-8")
    headers = metadata.split("\n\n", 1)[0]
    assert "License-Expression: Apache-2.0" in headers
    assert any(name.endswith(".dist-info/licenses/LICENSE") for name in names)
    assert "Requires-Dist: numpy" in headers
    assert sys.version_info >= (3, 11)
