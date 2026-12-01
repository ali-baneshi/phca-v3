# Demo and benchmark

Status: describes the CLI at `e742d7b`; verified 2026-12-01.

After installing the package as described in the README, run:

```sh
phca run --env grid --cycles 100 --seed 0 --out run.json
phca replay --session run.json
phca run --env grid --cycles 100 --seed 0 --relocate-goal-every 25
phca bench --sizes 5,10 --seeds 0,1 --cycles 100 --relocate-goal-every 25 --out bench.json
```

`run` prints a deterministic summary for a fixed seed in a fixed software
environment. The JSON `timing` field is measured separately and is not expected
to match between runs. `--quiet` suppresses the printed summary.
Without relocation, the agent may remain on a reached goal for the rest of the
run; relocation gives repeated attempts without counting occupancy as success.

When goal relocation is enabled, each attempt begins at the original start;
the initial layout and goal schedule match between selectors for the same seed.
Only the first arrival per attempt counts. An unfinished final interval is
censored; an unsuccessful full interval times out. Arrival-time averages include
successful attempts only. Goal occupancy and first arrival are not measures of
general learning or of physical performance.

Results use schema `phca.result.v2`. Replay accepts historical v1 files and
labels their older goal-event semantics. Invalid sessions exit with a usage
error. The output file contains measured timings and should not be compared
byte-for-byte when checking deterministic summaries.
