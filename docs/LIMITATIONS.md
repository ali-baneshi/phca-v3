# Limitations

Status: current known limits; checked against the working tree on 2026-12-25.

- The default GridWorld action policy is geometric, not prediction-selected.
  Predictor learning and goal navigation therefore do not establish that the
  learned predictor improves control.
- The prediction-scored policy is experimental. Historical outcomes use
  inconsistent gates and include a bound-related defect; they should not be
  treated as current results. Controller comparisons do not isolate the
  predictor's causal effect.
- Model prediction error, intrinsic drives, confidence, entropy and resource
  estimates are internal quantities. They are not validated measures of
  cognition, physical energy use, or safety.
- RBTA interrupts can replace a prediction-scored decision with a geometric
  or neutral fallback. Selector-mode counts and violation types must therefore
  accompany comparisons; disabling learning can also change these signals.
- The reproducible CLI omits time and time-derived energy checks from control.
  Other estimated bounds remain active; zero reported violations does not imply
  that the omitted checks passed. Direct library use defaults to real-time
  checks and can consequently vary with scheduling and system load.
- The demo exercises a small simulated environment. It does not establish
  performance on physical systems, robustness to arbitrary observations, or
  suitability for autonomous production use.
- The default CLI grid contains no walls. Its partial-observation mode retains
  a local 3×3 view and previously seen information, so it is not an opaque
  Manhattan-radius sensor. Its frontier policy is a simple heuristic; known
  goals and observed walls are available to the geometric planner.
- `--learning off` freezes predictor updates, not all adaptation elsewhere in
  the cognitive cycle. Scrambling is a control for candidate prediction
  content, not an ablation of every path by which the model affects a run.
- Episodic and semantic memory, consolidation, and their extra replay updates
  are archived. The reference predictor retains its own bounded replay buffer;
  it does not support the previous continual-memory experiments.
- Attention weighting, TSPL bias, detector-driven recovery and failure-cascade
  integration are archived. The remaining entropy-triggered neutral action does
  not establish that an unsafe situation will be detected or controlled.
- Focused tests cover invalid observations, model inputs, prediction errors,
  replay protection, resource readings and bounds, timing policy, optional
  Pendulum, unreachable goals and short large-grid runs; they do not establish
  robustness across all failure modes.
- Invalid post-action observations are rejected before prediction-error
  calculation, replay insertion, or predictor updates. Their prediction-error
  metric is explicitly missing with a reason; three consecutive invalid
  transitions enable a neutral-action safe mode until a valid transition
  recovers the cycle. With a cached Gymnasium observation, a rejected step
  also removes the source for the next transition. That step reports
  `stale_learning_state` if its target is valid. This costs one additional
  measurement unless a reset supplies a fresh observation.
- Invalid direct world-model inputs and non-finite hidden activations or
  gradients raise an explicit error before clipping can hide a fault. Loss
  and dropout reductions retry in float64 on float32 overflow; weights,
  momentum and predictions must still fit float32. Rejected predictions
  retain the last valid uncertainty snapshot. A rejected training call
  rolls back all its mini-batches, not the environment action.
- `ResourceBounds` requires finite active thresholds. `None` disables an
  optional check. Missing measurements are omitted; explicit `None`, NaN,
  infinity, and other non-numeric active measurements create finite,
  fail-closed RBTA violations and continue checking independent resources.
  Composite time and energy estimates cover only the submitted measurements;
  callers must supply an explicit unavailable reading for a required value.
  Memory and entropy are enforced per module, not as composite totals.
- In MDIM-enabled library cycles, regulation uses the previous completed
  prediction error, with an explicit zero initialization on the first cycle.
  The CLI grid disables MDIM.
- `CognitiveCycle.build_for_env(maze=True)` preserves `None` so GridWorld can
  generate its deterministic maze. An explicit empty obstacle list still
  requests an open grid.
- `GoalVector(drive_id=1).drive_name` maps to the corresponding supported drive
  name; unknown identifiers retain an explicit `unknown_drive_<id>` label.
- `--out` replaces the named file, and parent directories must already exist.
  Runs are local experiments with no authentication, isolation, deployment
  service, or real-time guarantee. Direct library interfaces beyond the CLI
  remain experimental and may change.
