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
test, and builds wheels from a clean source export and a temporary copy of the
working tree's Python, `build/`, and egg-info files. It plants a stale module
in the copy's `build/`; neither build modifies local artifacts or copies local
environment files. Both wheels must contain exactly the clean source modules
outside `tests/`. In separate environments, install `.[dev,continuous]` for
Gymnasium and Pendulum or `.[dev,mujoco]` for InvertedPendulum and Reacher
as well. Only skip optional tests when the required package is absent;
import and construction failures in installed packages must fail the test.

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
