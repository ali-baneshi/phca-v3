# PHCA: a cognitive-cycle research prototype

Status: describes the runtime at `1e751c8` and accompanying changes; verified 2026-12-01.

## What this does not do

PHCA does not demonstrate general intelligence, production safety, or that a
learned world model chooses better actions. The default GridWorld action policy
is geometric. A learned predictor is trained during the cycle, but the default
policy does not use it to select grid actions. The prediction-scored selector is
experimental and may perform worse. Resource quantities are partly estimates,
not measurements of physical energy or memory consumption.

The historical report of a catastrophic prediction-selector collapse was later
attributed to a resource-bound defect; the later correction also does not prove
the predictor is useful for control. See [limitations](docs/LIMITATIONS.md).

## Run the demo

Use Python 3.11 or 3.12 and a virtual environment:

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install .
phca run --env grid --cycles 100 --seed 0
```

The summary reports actions, first arrival, attempt outcomes, prediction error,
and resource-check outcomes. The CLI uses timing-independent resource checks:
wall-clock time and time-derived energy limits are not evaluated. The library's
normal enforcer still checks measured time and estimated energy. A seed fixes
the experiment within the same software environment; timing is recorded
separately and varies between runs.

```sh
phca bench --sizes 5,10 --seeds 0,1 --cycles 100 --relocate-goal-every 25 --out bench.json
phca replay --session bench.json
```

The benchmark compares geometry and the experimental learned selector. Each
selector receives the same seeded layout, start, and goal schedule. It reports
first arrivals, timed-out attempts, and incomplete attempts; mean arrival time
is conditional on success. Details and reproducible commands are in
[the demo guide](docs/DEMO.md).

## What is included

- A synchronous perception, prediction, action, learning and regulation cycle.
- A NumPy world model and a discrete GridWorld. Other legacy library paths remain
  during minimization; the supported entry points are the CLI commands above.
- An optional continuous Pendulum environment: install `.[mujoco]` and run
  `phca run --env pendulum`. The extra's legacy name is retained, but it
  installs Gymnasium rather than MuJoCo. GUI code is quarantined.
- An archive of removed code and its tests in [attic](attic/README.md).

Read [architecture](docs/ARCHITECTURE.md), [limitations](docs/LIMITATIONS.md),
and the [documentation map](docs/DOCUMENTATION_MAP.md). To run the checks:

```sh
python -m pip install -e '.[dev]'
pytest -q
```

License: [Apache 2.0](LICENSE).
