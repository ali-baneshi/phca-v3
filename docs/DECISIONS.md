# Current decisions

Status: describes decisions governing `1e751c8` and accompanying changes; verified 2026-12-01.

- Default GridWorld control uses geometry; the learned selector is experimental.
- NumPy is the sole hard runtime dependency. The MLP is the supported predictor;
  the graph predictor has been quarantined.
- Pendulum-v1 is the sole optional continuous environment; the legacy
  `mujoco` extra installs Gymnasium without MuJoCo.
- Cycle execution is synchronous; the experimental async path is quarantined.
- The separate opt-in confidence-gated selector is quarantined; the CLI retains
  geometry and experimental prediction-scored selection.
- The unused adaptive and agreement fallback gates are quarantined. The CLI's
  prediction-scored selection does not automatically fall back to geometry.
- The unused trace collector is quarantined; cycle observers receive metrics.
- CLI runs use timing-independent resource checks and disclose that omission.
- Results count attempts and distinguish unsuccessful or incomplete attempts.
- Removed code and its exclusive tests are quarantined in `attic/`.

The [historical decision log](../attic/docs/DECISIONS.md) retains the original
D-number headings, including superseded decisions. Use the
[D-number index](DECISION_INDEX.md) to locate a particular entry. The historical
log is evidence of previous reasoning, not a source of current behavior.
