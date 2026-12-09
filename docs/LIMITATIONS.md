# Limitations

Status: current known limits; checked against the working tree on 2026-12-09.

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
- Focused tests cover an unreachable GridWorld goal, one non-finite sensor
  reading, and a short large-grid run; they do not establish robustness across
  all failure modes.
- In MDIM-enabled library cycles, the drive context reads the newly initialized
  cycle metric's zero prediction error before the current error is computed,
  rather than the previous cycle's error. The CLI grid disables MDIM.
- `CognitiveCycle.build_for_env(maze=True)` supplies an empty obstacle list when
  no obstacles are specified, preventing `GridWorld` from generating the maze.
- `ResourceBounds` accepts NaN values. In `RBTAEnforcer`, a non-finite runtime
  or memory reading skips the remaining checks for that module; such readings
  can leave no violations and result in `CONTINUE`.
- `GoalVector(drive_id=1).drive_name` returns `unknown_drive_1` instead of the
  corresponding drive name. Direct library interfaces remain experimental.
- `--out` replaces the named file, and parent directories must already exist.
  Runs are local experiments with no authentication, isolation, deployment
  service, or real-time guarantee. Direct library interfaces beyond the CLI
  remain experimental and may change.
