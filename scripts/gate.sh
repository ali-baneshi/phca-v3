#!/usr/bin/env bash
# Offline gate for the minimization work.
#
# Runs on a supported interpreter with the project's runtime, test and build
# dependencies installed. Set PYTHON to select that interpreter.
#
# Usage: scripts/gate.sh [--fast]
set -euo pipefail

cd "$(dirname "$0")/.."

PY="${PYTHON:-python3}"
export PYTHONPATH="python${PYTHONPATH:+:$PYTHONPATH}"
export MUJOCO_GL=disabled

echo "[gate] import phca"
"$PY" -c "import phca; print('  import ok')"

if [ "${1:-}" != "--fast" ]; then
    echo "[gate] full test suite"
    "$PY" -m pytest -q -p no:cacheprovider --timeout=60
fi

echo "[gate] wheel build"
# Build from a clean export of the working tree (tracked + new, unignored files)
# so stale local build/ or *.egg-info directories cannot leak into the wheel.
WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT
mkdir -p "$WORK/src"
git ls-files -z --cached --others --exclude-standard \
    | while IFS= read -r -d '' f; do [ -e "$f" ] && printf '%s\0' "$f"; done \
    | tar --null -T - -cf - | tar -xf - -C "$WORK/src"
"$PY" -m pip wheel "$WORK/src" --no-deps --no-build-isolation \
    -w "$WORK/dist" -q 2>/dev/null

WHL="$(find "$WORK/dist" -name '*.whl' -print -quit)"
if [ -z "$WHL" ]; then
    echo "[gate] FAIL: no wheel produced" >&2
    exit 1
fi
echo "  wheel ok: $(du -h "$WHL" | cut -f1) $(basename "$WHL")"

echo "[gate] wheel contents"
"$PY" - "$WHL" <<'PY'
import sys
import zipfile

wheel = zipfile.ZipFile(sys.argv[1])
names = wheel.namelist()
leaks = [n for n in names if "/tests/" in n or n.startswith(("attic/", "logs/", "docs/"))
         or "/monitoring/" in n]
if leaks:
    print(f"  FAIL: {len(leaks)} unwanted entries, e.g. {leaks[:3]}", file=sys.stderr)
    sys.exit(1)
metadata = next(name for name in names if name.endswith('.dist-info/METADATA'))
if not wheel.read(metadata).decode('utf-8').split('\n\n', 1)[-1].strip():
    sys.exit('  FAIL: wheel description is missing')
if not any(name.endswith('/LICENSE') for name in names):
    sys.exit('  FAIL: wheel license is missing')
print(f"  ok: {len(names)} entries, no tests/attic/logs/docs/monitoring")
PY

echo "[gate] PASS"
