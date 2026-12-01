# Contributing

Status: describes the workflow at `42364c3`; verified 2026-12-01.

Use Python 3.11 or 3.12. Install `python -m pip install -e '.[dev,stats]'`.
Run `pytest -q`, `ruff check python/ scripts/ --no-cache`, and
`PYTHON=python ./scripts/gate.sh` before submitting changes. The gate imports
the package, runs all collected tests and checks a wheel built from a clean
export. Install `.[mujoco]` to exercise the optional continuous environment.

Add a failing behavior test before changing behavior. Move tests protecting
removed functionality into `attic/` with that functionality; preserve tests of
the supported behavior. Update the documentation and attic ledger alongside
changes. Report scientific results only with the command and environment needed
to reproduce them, and distinguish estimates from measurements.
