# Demo and benchmark

Status: current CLI guide; checked against the working tree on 2026-12-25.

After installing the package as described in the README, run:

```sh
phca run --env grid --cycles 100 --seed 0 --out run.json
phca replay --session run.json
phca run --env grid --cycles 100 --seed 0 --relocate-goal-every 25
phca bench --sizes 5,10 --seeds 0,1 --cycles 100 --relocate-goal-every 25 --out bench.json
phca bench --sizes 10 --seeds 0-2 --selectors geometry,learned,random --learning off
```

`run` prints a deterministic summary for a fixed seed in a fixed software
environment. The JSON `timing` field is measured separately and is not expected
to match between runs. `--quiet` suppresses the printed summary, but logging
messages may still be emitted. The code does not interpret `PHCA_LOG_LEVEL`.
Without relocation, the agent may remain on a reached goal for the rest of the
run; relocation gives repeated attempts without counting occupancy as success.

When goal relocation is enabled, each attempt begins at the original start;
the initial layout and goal schedule match between selectors for the same seed.
Only the first arrival per attempt counts. An unfinished final interval is
censored; an unsuccessful full interval times out. Arrival-time averages include
successful attempts only. Goal occupancy and first arrival are not measures of
general learning or of physical performance.

The default grid is empty of walls. `--partial-obs-radius 2` remembers walls
in a square around the agent and reveals the goal by Manhattan distance. The
local 3×3 view, including diagonal cells, is always visible. It is therefore
not a strict Manhattan-radius observation mask. The geometry selector follows
a simple nearest-unobserved frontier before seeing the goal; once it knows
the goal, it plans using observed walls rather than the hidden map.

The learned selector combines model predictions with other signals and, by
default, defers tied scores to the geometric planner. `--tie-policy first`
reproduces the old action-index rule, while `random` breaks ties with a seeded
stream. The random selector uses a separate stream derived from the run seed.
An RBTA interrupt can substitute a geometric or neutral action for candidate
scoring, recorded as `rbta_limited_fallback` in selector-mode counts.
`--model-input scrambled` permutes only the candidate predictions presented to
the scorer; `--learning off` freezes predictor weights and replay updates while
retaining prediction and error reporting. These are controls, not proof that
the predictor causes any difference in control.

All CLI grid selectors use the fixed extrinsic navigation goal instead of
switching between intrinsic drives. This changes the prediction-scored path
relative to earlier results, so outcomes from the two configurations should
not be pooled. Direct library configurations may still enable intrinsic drives.
Grid reference runs train with the predictor's own replay buffer; the episodic
store and consolidation replay are archived. This also changes learning
relative to earlier runs. A selector can fail every attempt, and averages over
successful arrivals are then absent.

New results use schema `phca.result.v5`; `replay` reprints stored summaries rather
than executing a trajectory. It also accepts historical v1–v5 files and labels
v1's older goal-event semantics. Invalid sessions exit with a usage error.
The JSON `timing` fields are measured and vary between runs.

Use `--frontier-fallback` with `--selector learned` only for the documented
post-hoc exploratory policy. It is disabled by default and is recorded in the
result configuration and selector-mode counts.

For the optional headless Pendulum, install `.[continuous]` and run
`phca run --env pendulum --cycles 100 --seed 0`. The older `.[mujoco]` extra
remains available for MuJoCo environments. Grid-only options are rejected for
Pendulum. Seeds must be integers from 0 through 4294967295.
Benchmark seed and size lists are limited to 10,000 entries. `--out` replaces
an existing file; create its parent directory before running.
