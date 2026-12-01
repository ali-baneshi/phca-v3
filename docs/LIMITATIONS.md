# Limitations

Status: describes known limits at `42364c3`; verified 2026-12-01.

- The default GridWorld action policy is geometric, not prediction-selected.
  Predictor learning and goal navigation therefore do not establish that the
  learned predictor improves control.
- The experimental prediction-scored policy is not validated as superior to a
  geometric or random baseline. Historical outcomes use inconsistent gates and
  include a bound-related defect; they should not be treated as current results.
- Model prediction error, intrinsic drives, confidence, entropy and resource
  estimates are internal quantities. They are not validated measures of
  cognition, physical energy use, or safety.
- The reproducible CLI omits time and time-derived energy checks from control.
  Other estimated bounds remain active; zero reported violations does not imply
  that the omitted checks passed. Direct library use defaults to real-time
  checks and can consequently vary with scheduling and system load.
- The demo exercises a small simulated environment. It does not establish
  performance on physical systems, robustness to arbitrary observations, or
  suitability for autonomous production use.
- Focused tests cover an unreachable GridWorld goal, one non-finite sensor
  reading, and a short large-grid run; they do not establish robustness across
  all failure modes.
- This minimization is not complete. The package retains legacy pathways and
  dependencies used by tests and optional experiments; see the audit directory.
