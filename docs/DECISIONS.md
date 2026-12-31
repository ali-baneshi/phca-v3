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
- HPM composite-bound calculation remains in the cycle: preflight and
  postflight resource checks use it, and replacing it with constants would
  change resource behavior without an established equivalence. Its small size
  is not by itself a reason to remove it.
- Invalid post-action transitions are rejected before PEU, replay, and model
  learning. Their prediction error is represented as missing with a reason;
  repeated invalid transitions trigger a neutral-action safe mode. ASI may
  reuse previous sensor values for control, never to invent a learning target.
- Gymnasium steps with an invalid observation preserve reward and termination,
  report `info["observation_error"]`, and cannot score a goal. The wrapper
  keeps its last valid observation and marks it stale. The first valid step
  refreshes that cache; learning needs two valid endpoints. A valid reset
  immediately supplies a fresh source. Invalid resets raise `ValueError`.
- One `WorldModelMLP.learn()` call is the unit of recovery. A failed update,
  including a later replay mini-batch, restores weights, momentum, replay,
  sampling RNG and training diagnostics. Updates replace parameter arrays,
  so rollback keeps old references and the overwritten replay slot rather
  than copying all weights or replay data.
- Resource enforcement fails closed for explicit invalid active measurements.
  Omitted dictionary keys remain omitted measurements, `None` bounds disable a
  check, and independent resource checks continue after an invalid reading.
  Bounds and readings require finite real scalars (no strings or booleans);
  negative readings are invalid. Registration copies and revalidates bounds.
  Change them through `update_bounds()`, not by editing a previously supplied
  object. Sensor counts are nonnegative integers. The configured failure
  limit is a positive integer; a per-cycle override can be zero because ASI
  uses `sensor_dim // 3`. Invalid limits raise `ValueError`; invalid counts
  produce a critical sensor violation with a missing measurement.
- Warmup omits time and energy at every depth. Timing-independent control
  omits time and composite energy, retaining the separate operation-based
  G' energy check after warmup, including in minimal cycles that skip MDIM.
  An active composite bound includes readings
  from unbounded descendants. Each dimension uses only supplied readings;
  empty subtrees incur no overhead. A bad leaf is reported once per resource,
  and an overflowing sum is reported at its source. Neither creates a
  numeric total for its ancestors. Sibling and other resource checks continue.

## 2026-12-02: explicit tie policy for the prediction-scored selector

Previously, when every candidate action received the same score, the selector
returned the first candidate evaluated, which is MOVE_N. Historical tests
showed frequent ties and repeated movement toward the north wall (M1).

`InterventionConfig.tie_policy` now resolves ties explicitly:

- `defer` (default): use the geometric planner's action.
- `random`: sample among the tied candidates with a per-cycle seeded RNG.
- `first`: the historical tie rule, useful for a controlled comparison but not
  sufficient to reproduce every aspect of an old release.

The default is `defer` because a flat score supplies no model preference. It
makes the learned selector a planner with prediction-scored overrides; results
under `defer` do not establish that prediction improves control. The old
comparison also mixed in resource-enforcer effects (M1).

That change also made `prediction_mode="scramble"` permute candidate
predictions, but it still changed the separate pre-action prediction. The CLI
control described below separates those effects.

At that change, the four geometry golden runs were unchanged and the learned
goldens were regenerated. Later deliberate cycle and resource changes required
additional updates to the fixtures.

## 2026-12-09: experiment controls and optional Pendulum

The CLI now derives random-selector actions, random tie breaks and candidate
permutations from the run seed and independent stream identifiers. The
`--model-input scrambled` control affects candidate scoring only; the legacy
library `prediction_mode="scramble"` retains its pre-action behavior.
`--learning off` freezes model weight updates, including internal replay,
while leaving prediction and error calculation active. Persisted results now
use schema v5 and replay accepts v1–v5; historical v4 artifacts remain
readable and unchanged.

Pendulum needs Gymnasium but not MuJoCo, so `.[continuous]` installs its
dependency. Explicit grid-only options are rejected for Pendulum rather than
silently ignored. These changes correct the comparison controls; they do not
establish that the learned selector improves control.

The separate sensor-noise injector and its exclusive tests are archived. The
reference cycle retains observation sanitization and the moving-obstacle test;
simulated noise is no longer a supported builder option. The archive ledger
identifies the pre-removal cycle and mixed integration test.

The separate confidence-gated and adaptive-agreement selector families and
their calibration probes are archived. They were not CLI comparison modes;
their removal changes direct-library experimental configurations, which now
fail when supplied as retired options. The prediction-scored selector still
supports explicit tie policies and its default planner fallback on ties.

The CLI grid comparison now fixes the navigation goal instead of switching
among MDIM drives. This intentionally changes the task context for the
prediction-scored selector; earlier results and golden runs are not directly
comparable. Direct library configurations retain their existing drive control.
The episodic store, consolidation and their additional replay updates are now
archived across both CLI and direct builders. The MLP's internal replay buffer
remains. This changes training and can change prediction errors and actions;
it is not a behavior-preserving cut. Recovery no longer forces consolidation.

An RBTA interrupt previously restricted the learned selector to candidate index
zero, so a resource violation could silently force MOVE_N and make the tie
policy irrelevant. When the candidate budget is one, the discrete selector
now uses the geometric action if the goal is known, otherwise the neutral
action, without candidate rollouts. It records `rbta_limited_fallback` instead
of reporting a prediction-scored decision. Random and ordinary geometry
selection do not evaluate model candidates and are not changed by this rule.
This is a control-policy change, not evidence that prediction improves control.

The geometry selector previously fell through to model scoring before a
partially observed goal was seen, and its BFS used the full wall map once the
goal was known. It now chooses a nearest observed-map frontier without model
rollouts while the goal is unknown, and BFS uses observed walls. These changes
make the partial-observation comparison match its stated inputs; the default
CLI grid has no walls, and the frontier rule is a simple baseline, not an
optimal exploration algorithm.

## 2026-12-25: explicit integrity and observability contract

Invalid post-action observations and invalid direct world-model inputs are
rejected before replay or parameter updates. Their prediction error is an
explicit missing value with a machine-readable status and reason. Resource
bounds require finite active thresholds; invalid active measurements and
invalid composite measurements fail closed while independent checks continue.

Persisted CLI results use schema v5. Replay accepts v1 through v5, while the
historical v4 selector artifact and preregistration remain unchanged. v5 adds
attempt-level evidence for goal discovery, movement, stationary behavior,
neutral actions, fallback reasons, and prediction-scored decisions before the
first arrival. Post-arrival cycles are excluded from that causal count.

The learned selector's geometric frontier fallback is opt-in through
`--frontier-fallback` and the corresponding library intervention field. It is
restricted to the RBTA-limited, unknown-goal case and is recorded distinctly;
the default learned selector retains its neutral fallback.

## Historical record

The [historical decision log](../attic/docs/DECISIONS.md) keeps the original
D-numbered entries, including superseded ones. Use the
[D-number index](DECISION_INDEX.md) to locate an entry. The historical log is
evidence of earlier reasoning, not a description of current behaviour.
