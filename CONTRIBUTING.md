# Contributing

Use Python 3.11 or 3.12. Install the development tools with
`python -m pip install -e '.[dev]' 'setuptools>=77'`.

Before submitting a change, run:

```sh
pytest -q
ruff check python/ scripts/ --no-cache
PYTHON=python ./scripts/gate.sh
```

The gate checks the interpreter, imports the package, runs every collected
test, and builds two wheels: one from a clean export of the tracked tree and
one from the working tree with a stale module planted in `build/`. Both must
contain exactly the modules under `python/phca/` outside `tests/`. Install
`.[mujoco]` to exercise the optional Pendulum environment.

Write a failing behaviour test before changing behaviour. When behaviour
changes on purpose, regenerate the golden runs with
`PHCA_REGENERATE_GOLDEN=1 pytest python/tests/test_golden_runs.py` and record
the reason in `docs/DECISIONS.md`. Move tests that protect removed
functionality to `attic/` together with that functionality, and keep tests of
supported behaviour.

Update the document that owns a fact in the same change as the code or
evidence it describes. Every number in documentation must name the command
that produces it and the environment it was measured in; put such numbers in
`docs/MEASUREMENTS.md`. Distinguish estimates from measurements.
