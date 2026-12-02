# Current decisions

Each entry records a decision that governs current behaviour. Supporting
numbers live in [measurements](MEASUREMENTS.md).

- Default GridWorld control uses the geometric planner. The prediction-scored
  selector is experimental and is selected with `--selector learned`.
- NumPy is the only hard runtime dependency. The NumPy MLP is the supported
  world model; other world models are archived.
- CLI runs use timing-independent resource checks and say so in their output.
- Results count attempts and distinguish success, timeout, and censored
  attempts.
- Removed code and its exclusive tests are archived in `attic/`.

## 2026-12-02: explicit tie policy for the prediction-scored selector

Previously, when every candidate action received the same score, the selector
returned the first candidate evaluated, which is MOVE_N. Ties occurred in a
third or more of prediction-scored cycles (M1), and the agent repeatedly
walked into the north wall.

`InterventionConfig.tie_policy` now resolves ties explicitly:

- `defer` (default): use the geometric planner's action.
- `random`: sample among the tied candidates with a per-cycle seeded RNG.
- `first`: the historical behaviour, kept for reproducing old results.

The default is `defer` because a flat score means the model has no preference,
and deferring is the only option that did not collapse performance (M1). This
makes the learned selector a planner with prediction-scored overrides; results
under `defer` must not be reported as evidence that prediction improves
control.

The same change makes `prediction_mode="scramble"` a usable null control. It
now permutes each candidate's predicted state with a seeded per-cycle RNG
inside the selector. Before, it used the global NumPy RNG and only affected
the prediction made before action selection.

The four geometry golden runs are unchanged. The four learned golden runs were
regenerated.

## Historical record

The [historical decision log](../attic/docs/DECISIONS.md) keeps the original
D-numbered entries, including superseded ones. Use the
[D-number index](DECISION_INDEX.md) to locate an entry. The historical log is
evidence of earlier reasoning, not a description of current behaviour.
