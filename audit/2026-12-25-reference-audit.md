# PHCA-v3 Independent Audit — 2026-12-25

## Scope and provenance

This audit records an independent inspection of the working tree at
`62dc27a2e1d754dcffcfe20cb11c981aebd1c238` on branch `main` before
implementation changes. The initial working tree was clean. The inspected
runtime was CPython 3.14.10 on x86_64 Linux (kernel 6.12.122-1-Manjaro), with
NumPy 2.4.6, Gymnasium 1.3.0, MuJoCo 3.10.0, OpenBLAS 0.3.31.188.0, and Ruff
installed. A Python 3.12.8 environment was also available but lacked optional
test fixtures and packages required by the complete development matrix; no
Python 3.11 installation was available.

The historical selector artifact `results/selector-study/raw.json` retained
its expected SHA-256
`c166c0a3c8afbb34275944101c63e4982ccf3327205fc458af5d83d1b0defb0f`.

## Baseline checks

- Python 3.14 collected 411 tests; the full optional-dependency suite passed
  (`411 passed`), and Ruff passed.
- `scripts/gate.sh --fast` rejected Python 3.14 because the project supports
  Python 3.11–3.12; this is an environment mismatch, not a source failure.
- Python 3.12.8 collected the core suite but reported six errors because
  `pytest-mock` was absent; 359 tests passed and 6 were skipped. This run is
  incomplete evidence and is not used as an acceptance baseline.
- The exact preregistered selector command reproduced the historical
  behavioral results under Python 3.14/NumPy 2.4.6: geometry 212/240, learned
  50/240, random 22/240. All raw result fields matched the committed artifact
  except the environment metadata.
- A runtime-only exploratory frontier fallback reproduced 213/240 on the same
  30 seeds. This remains post-hoc exploratory evidence and is not a target or
  preregistered result.

## Confirmed issues

### PHCA-AUD-001 — Post-action observation bypasses sanitization (P0)

- **Files/functions:** `python/phca/core/cycle.py`,
  `_run_learning_phase`; `python/phca/world_model/mlp.py`, `learn`.
- **Reproduction:** monkeypatch GridWorld `step()` to return one NaN in the
  post-action observation, then run three cycles.
- **Observed:** the first cycle records a NaN prediction error, inserts a
  nonfinite replay target, and updates nonfinite model parameters. A later
  valid cycle remains contaminated and eventually fails with
  `ValueError: probabilities contain NaN`. No explicit failure event is
  emitted and RBTA returns `CONTINUE`.
- **Expected:** invalid transitions are rejected before replay or learning,
  reported with a machine-readable reason, and the next valid transition can
  proceed from the last valid model state.
- **Root cause:** the post-action observation is cast directly into a
  `StateVector` instead of passing through the normal sanitizer; model and
  replay boundaries also lack finite-value validation.
- **Correction/test strategy:** validate shape and finiteness at the cycle and
  model boundaries, skip prediction-error and learning updates for invalid
  transitions, preserve bookkeeping, expose explicit missing metrics, and add
  deterministic tests for NaN, infinities, overflow, shape errors, repeated
  invalid transitions, replay-after-invalid, and learning disabled/enabled.
- **Compatibility/experimental impact:** persisted metric records need an
  explicit missing-value policy; valid transition behavior remains unchanged.

### PHCA-AUD-002 — Resource bounds accept nonfinite thresholds (P0)

- **Files/functions:** `python/phca/config.py`, `ResourceBounds.__post_init__`.
- **Reproduction:** instantiate `ResourceBounds` with NaN, positive infinity,
  or negative infinity for each resource field.
- **Observed:** all nonfinite values are accepted because comparisons with NaN
  are false and infinities are not rejected.
- **Expected:** finite thresholds satisfy their documented positivity or
  non-negativity contract; an omitted optional limit remains distinguishable
  from an invalid numeric limit.
- **Correction/test strategy:** validate every configured threshold explicitly
  and document disabled/omitted semantics; add field-by-field tests.

### PHCA-AUD-003 — Nonfinite active measurements fail open and suppress checks (P0)

- **Files/functions:** `python/phca/regulation/rbta_enforcer.py`,
  `check_cycle`; cycle preflight/postflight integration.
- **Reproduction:** pass NaN or infinity as runtime, memory, energy, or entropy,
  including a nonfinite runtime combined with excessive memory.
- **Observed:** the module check can return `CONTINUE`; a module-level
  `continue` suppresses independent checks, and entropy logs can become
  nonfinite. A legitimate memory violation can therefore be hidden.
- **Expected:** invalid active measurements fail closed with finite violation
  data and `TERMINATE`, while independent checks continue. Timing-independent
  mode omits only intentionally omitted time-derived checks.
- **Correction/test strategy:** represent missing/disabled/invalid values
  explicitly, emit finite fail-closed violations, remove suppression between
  independent checks, and cover composition, warmup, carry-over, and recovery.

### PHCA-AUD-004 — MDIM consumes the current zero prediction error (P1)

- **Files/functions:** `python/phca/core/cycle.py`, regulation/MDIM goal
  generation.
- **Reproduction:** enable MDIM and capture the goal-generation context over
  multiple cycles.
- **Observed:** context prediction error is `0.0` on each cycle even though
  the completed cycle errors are nonzero and `_last_prediction_error` holds
  the previous value.
- **Expected:** the first cycle uses an explicitly documented initialization;
  subsequent regulation uses the previous completed prediction error without
  future-information leakage.
- **Correction/test strategy:** pass the previous completed error into
  regulation and test first-cycle, skipped-feedback, invalid-feedback, and
  intervention cases.

### PHCA-AUD-005 — Maze generation collapses unspecified obstacles to empty (P1)

- **Files/functions:** `python/phca/core/cycle.py`, `build_for_env`.
- **Reproduction:** compare `GridWorld(..., maze=True, obstacles=None)` with
  `CognitiveCycle.build_for_env(..., maze=True, obstacles=None)`.
- **Observed:** direct construction generates maze walls; the builder passes
  `[]` and creates an open grid. Explicit `[]` and explicit obstacles are not
  distinguished from unspecified configuration.
- **Expected:** `None` requests default maze generation, `[]` requests an
  explicitly empty obstacle set, and explicit obstacles remain unchanged.
- **Correction/test strategy:** preserve `None` through the builder and add
  deterministic seeded tests for all three configurations.

### PHCA-AUD-006 — GoalVector drive-name mapping is incorrect (P1)

- **Files/functions:** `python/phca/core/cycle.py`, `GoalVector.drive_name`.
- **Reproduction:** construct `GoalVector` for drive IDs 1–6.
- **Observed:** every supported ID returns `unknown_drive_<id>` because enum
  values are semantic strings rather than `D1`-style names.
- **Expected:** supported IDs map to the corresponding `DriveID` values and
  unknown IDs retain an explicit unknown representation.
- **Correction/test strategy:** use the enum member mapping directly and test
  all supported and unknown identifiers.

## Architectural observations

The active lifecycle is observation sanitization → state construction →
prediction → regulation/goal generation → RBTA preflight → action selection →
environment execution → feedback/learning → replay and metrics serialization.
Mutable state crosses these phases through the cycle metrics, predictor model,
RBTA carry-over state, replay buffer, and trace collector. The post-action path
currently bypasses the first boundary, and RBTA measurement validity is not
represented separately from ordinary numeric values. These are the primary
repair seams; broad architectural replacement is not justified by this audit.

## Evidence classification

The 212/240, 50/240, and 22/240 selector results are independently reproduced
behavioral outcomes, not new preregistered evidence. The 213/240 frontier
fallback result is exploratory. The Python 3.14/NumPy 2.4.6 run matched the
historical navigation outcomes while differing in environment metadata; this
supports behavioral equivalence for that artifact, not byte-identical or
cross-platform numerical reproducibility.

## Planned correction boundary

The implementation will preserve the historical raw artifact and default
neutral fallback, add explicit invalid/missing semantics, fail closed on
invalid active resource measurements, version any changed persisted result
contract, and keep exploratory fallback behavior opt-in.
