# Current state before the v0.2 work

Baseline record for the changes planned in `audit/planned-v0.2.md`.
Recorded 2026-12-01 from a clean working tree. Treat these numbers as the
reference for later comparisons; do not overwrite this file.

## Git

```
$ git status --short --branch
## main...origin/main

$ git rev-parse HEAD
728c74b2f690d1af84105136a5a8a9f1c0837404

$ git rev-parse HEAD^{tree}
501d72589d85b9342ced868fd5236a361bf2b6a5

$ git rev-parse 7bbb1ef^{tree}
501d72589d85b9342ced868fd5236a361bf2b6a5

$ git diff --stat 7bbb1ef HEAD
(empty)
```

`728c74b` is a revert commit whose parent is `9cae894`. The cut commits
`1e751c8`..`9cae894` remain reachable; nothing in this baseline assumes that
HEAD equals `7bbb1ef`, only that the trees match.

## Tracked content

| Measure | Value | Command |
|---|---:|---|
| Tracked files | 739 | `git ls-files \| wc -l` |
| Tracked bytes | 60,241,807 | `git ls-tree -r -l HEAD \| awk '{b+=$4} END{print b}'` |
| `attic/` files | 608 | `git ls-tree -r HEAD -- attic \| wc -l` |
| `attic/` bytes | 59,384,385 | `git ls-tree -r -l HEAD -- attic \| awk '{b+=$4} END{print b}'` |
| Package Python, excluding tests | 11,998 lines | `git ls-files 'python/phca/*.py' 'python/phca/**/*.py' \| grep -v '/tests/' \| xargs wc -l` |
| Test Python | 6,861 lines in 45 files | same selection restricted to test paths |
| Collected tests | 462 | `PYTHONPATH=python python3 -m pytest --collect-only -q` |

Ignored local data, present and intentionally untouched: `logs/` (12 GB),
`.venv/` (586 MB), `.tmp/` (31 MB), `build/` (2.0 MB), caches, and empty
`.env*`/JS scaffolding files. None of these are tracked.

## Environment used for the Python measurements

| Item | Value |
|---|---|
| Interpreter | CPython 3.14.7 (repository default on this machine) |
| NumPy | 2.4.6 |
| pytest | 9.0.3 |
| gymnasium / mujoco | 1.3.0 / 3.10.0 |
| Parallelism guard | `OPENBLAS_NUM_THREADS=1` |

The declared development environment is different and is also recorded:
CPython 3.12.12 with NumPy 1.26.4 and the `.[dev]` extra, installed from a
clean export of the tracked tree into a fresh virtual environment.

## Test results

```
$ OPENBLAS_NUM_THREADS=1 MUJOCO_GL=disabled PYTHONPATH=python python3 -m pytest -q -p no:cacheprovider --timeout=90
462 passed in 37.14s
```

Clean export, CPython 3.12.12, `.[dev]` only (optional extras absent):

```
418 passed, 4 skipped in 32.35s
```

Clean export, CPython 3.12.12, `.[dev,mujoco]`:

```
462 passed in 34.56s
```

`ruff check python/ scripts/ --no-cache` exits 0.

## Wheel

Clean export of the tracked tree, built with `uv build --wheel`:

| Measure | Value |
|---|---:|
| Wheel size | 151,617 bytes |
| Entries | 54 |
| Python modules | 48 |
| Uncompressed payload | 521,051 bytes |
| `tests/`, `monitoring/`, `attic/`, `logs/` entries | 0 |

Same source tree copied with the ignored `build/` directory present, so the
only difference is the stale cached build output:

| Measure | Value |
|---|---:|
| Entries | 166 |
| Stale entries | 106 |

The stale entries include `phca/*/tests/`, `phca/monitoring/`,
`phca/evaluation/{runner,metrics,continual}/`, and removed environment
modules. `scripts/gate.sh` and CI both build from clean trees and therefore
cannot detect this.

## CLI behaviour at this commit

Commands run with `OPENBLAS_NUM_THREADS=1 PYTHONPATH=python`:

| Command | Result |
|---|---|
| `run --cycles 100 --seed 0` | first goal cycle 2; actions N1/E2/STAY96/W1; PE 14.255 -> 1.829; 0 violations |
| `run --cycles 100 --seed 0 --relocate-goal-every 25` | 4 attempts, 4 successes; 30 violations, all `MDIM`/`ENTROPY` |
| `run ... --selector learned` | 2 successes of 4 attempts, 2 timeouts; 37 violations |
| `bench --sizes 5,10 --seeds 0,1,2 --cycles 100 --relocate-goal-every 25` | geometry 12/12 attempts both sizes; learned 4/12 at 5x5, 0/12 at 10x10 |
| `run --env pendulum --cycles 5 --seed 0` | prints `size=5 selector=geometry`; both are ignored on this path |
| `replay --session <run.json>` | re-renders the stored summary; no cycles are executed |

Two same-seed runs produce identical `summary` blocks and different `timing`
blocks.

## 30-seed paired protocol (throwaway script, 2026-12-01)

200 cycles, goal relocated every 25 cycles (8 attempts per seed), checks made
timing-independent, 30 seeds, current code. Not yet reproducible from the
product; promoting it into `phca bench` is part of the plan.

| Arm | 5x5 successes | 10x10 successes |
|---|---:|---:|
| geometry | 240/240 | 240/240 |
| learned | 71/240 | 14/240 |
| learned, MDIM disabled | - | 10/240 |
| learned, model learning disabled | - | 13/240 |
| uniform random | 85/240 | 26/240 |

Tie handling at 10x10 (10 seeds, 8 attempts): current index order 3/80;
random among tied candidates 5/80; defer to the geometric planner 32/80.
The learned selector's candidate scores are exactly tied in 44-62% of cycles
at 10x10, and the first candidate (MOVE_N) wins those ties.

Partial observability (`partial_obs_radius=2`, 10x10, 10 seeds): geometry
15/80, learned 1/80, learned with planner tie fallback 10/80, random 11/80.
`action_slip=0.15` (8 seeds): geometry 64/64, learned 3/64, random 4/64.

These measurements come from an uncommitted script and are quoted here as
investigation evidence, not as product claims.
