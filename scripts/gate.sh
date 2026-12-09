#!/usr/bin/env bash
# Offline verification gate.
#
# Requires a supported interpreter (Python 3.11 or 3.12) with the `.[dev]`
# extra and setuptools>=77 installed. Set PYTHON to select it.
#
# Usage: scripts/gate.sh [--fast]
#   --fast  skip the test suite; still checks import and both wheel builds.
set -euo pipefail

cd "$(dirname "$0")/.."

PY="${PYTHON:-python3}"
export PYTHONPATH="python${PYTHONPATH:+:$PYTHONPATH}"
export MUJOCO_GL=disabled
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"

echo "[gate] interpreter"
"$PY" - <<'PY'
import sys
import numpy
print(f"  python {sys.version.split()[0]}, numpy {numpy.__version__}")
if not ((3, 11) <= sys.version_info[:2] <= (3, 12)):
    sys.exit("  FAIL: use Python 3.11 or 3.12 (requires-python in pyproject.toml)")
PY

echo "[gate] import phca"
"$PY" -c "import phca; print('  import ok')"

if [ "${1:-}" != "--fast" ]; then
    echo "[gate] full test suite"
    "$PY" -m pytest -q -p no:cacheprovider --timeout=120
fi

WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT

build_wheel() {
    # $1 = source directory, $2 = output directory
    mkdir -p "$2"
    (cd "$1" && env -u PYTHONPATH "$PY" -W ignore -c \
        "import sys; from setuptools import build_meta; print(build_meta.build_wheel(sys.argv[1]))" \
        "$2" >/dev/null 2>"$2/build.log") || { cat "$2/build.log" >&2; exit 1; }
    find "$2" -name '*.whl' -print -quit
}

echo "[gate] wheel from a clean export"
mkdir -p "$WORK/clean"
git ls-files -z --cached --others --exclude-standard \
    | while IFS= read -r -d '' f; do if [ -e "$f" ]; then printf '%s\0' "$f"; fi; done \
    | tar --null -T - -cf - | tar -xf - -C "$WORK/clean"
CLEAN_WHL="$(build_wheel "$WORK/clean" "$WORK/dist-clean")"

echo "[gate] wheel from the working tree (stale build/ output must not leak)"
mkdir -p "$WORK/tree"
cp -a "$WORK/clean/." "$WORK/tree/"
find python/phca -type f -name '*.py' -print0 \
    | tar --null -T - -cf - | tar -xf - -C "$WORK/tree"
if [ -d build ]; then cp -a build "$WORK/tree/build"; fi
if [ -d python/phca.egg-info ]; then
    mkdir -p "$WORK/tree/python/phca.egg-info"
    cp -a python/phca.egg-info/. "$WORK/tree/python/phca.egg-info/"
fi
mkdir -p "$WORK/tree/build/lib/phca/monitoring"
echo "STALE = True" > "$WORK/tree/build/lib/phca/monitoring/gate_sentinel.py"
TREE_WHL="$(build_wheel "$WORK/tree" "$WORK/dist-tree")"

echo "[gate] wheel contents"
"$PY" - "$CLEAN_WHL" "$TREE_WHL" "$WORK/clean/python" <<'PY'
import pathlib
import sys
import zipfile

source = pathlib.Path(sys.argv[3])
expected = {
    path.relative_to(source).as_posix()
    for path in (source / "phca").rglob("*.py")
    if "tests" not in path.parts
}
clean_names = None
for label, wheel_path in (("clean", sys.argv[1]), ("working tree", sys.argv[2])):
    wheel = zipfile.ZipFile(wheel_path)
    names = wheel.namelist()
    if len(names) != len(set(names)):
        sys.exit(f"  FAIL ({label}): duplicate wheel entries")
    if clean_names is None:
        clean_names = set(names)
    elif set(names) != clean_names:
        sys.exit(f"  FAIL ({label}): extra={sorted(set(names) - clean_names)}, "
                 f"missing={sorted(clean_names - set(names))}")
    modules = {name for name in names if name.endswith(".py")}
    if modules != expected:
        extra = sorted(modules - expected)[:5]
        missing = sorted(expected - modules)[:5]
        sys.exit(f"  FAIL ({label}): extra={extra} missing={missing}")
    metadata_name = next(name for name in names if name.endswith(".dist-info/METADATA"))
    metadata = wheel.read(metadata_name).decode("utf-8")
    headers, _, body = metadata.partition("\n\n")
    if "License-Expression: Apache-2.0" not in headers:
        sys.exit(f"  FAIL ({label}): license expression missing")
    if not any(name.endswith(".dist-info/licenses/LICENSE") for name in names):
        sys.exit(f"  FAIL ({label}): license file missing")
    if not body.strip():
        sys.exit(f"  FAIL ({label}): long description missing")
    size = pathlib.Path(wheel_path).stat().st_size
    print(f"  ok ({label}): {len(names)} entries, {len(modules)} modules, {size} bytes")
PY

echo "[gate] PASS"
