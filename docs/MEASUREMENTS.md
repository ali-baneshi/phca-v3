# Measurements

Every quantitative statement in the current documentation comes from this
file. Each entry names the command, the software environment, and the date.
Results depend on the environment; do not compare numbers from different
entries unless the environments match.

Unless stated otherwise, runs use `OPENBLAS_NUM_THREADS=1`, timing-independent
resource checks (the CLI default), 200 cycles, and a goal relocated every 25
cycles, which gives 8 attempts per seed. An attempt succeeds when the agent
first reaches the goal within its interval.

## M1. Selector tie policy, 30 seeds (2026-12-02)

Environment: CPython 3.12.12, NumPy 1.26.4, Linux x86_64.

Command: `python /tmp/phca-impl/tie_compare.py` (an investigation script, not
part of the package; superseded by `phca bench` in M2).

| Size | geometry | learned, `first` | learned, `random` | learned, `defer` |
|---:|---:|---:|---:|---:|
| 5 | 240/240 | 71/240 | 89/240 | 239/240 |
| 10 | 240/240 | 14/240 | 19/240 | 98/240 |

`first` reproduces the selector before the tie-policy change. With flat
candidate scores it returned the first candidate, MOVE_N.

Measured on the same environment, 5 seeds × 200 cycles: candidate scores were
exactly tied in 43% of prediction-scored cycles at 5×5 and 33% at 10×10.

Interpretation: most of the learned selector's earlier failure came from the
tie rule. Under `defer`, tied cycles are resolved by the geometric planner,
so `defer` results are a mixture of prediction-scored and planner decisions.
They do not show that the learned model improves control.
