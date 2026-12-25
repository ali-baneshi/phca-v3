# Changelog

Status: current release notes; checked against the working tree on 2026-12-09.

## Unreleased

- Added installable `phca run`, `bench`, and `replay` commands.
- Quarantined the Observatory, unused evaluation harnesses, and environment helpers.
- Made the NumPy MLP the default world model and NumPy the only core dependency.
- Made seeded CLI control independent of wall-clock resource estimates and
  distinguished goal attempts from repeated occupancy.
- Quarantined the non-default graph predictor and historical research artifacts.
- Added seeded selector controls, fixed navigation goals, partial observations,
  optional Pendulum without MuJoCo, and result schema v5.
- Added explicit missing prediction-error metrics, fail-closed invalid-resource
  handling, deterministic clock injection for timing tests, and v5 attempt-level
  observability fields.
- Added an opt-in learned-selector frontier fallback for exploratory runs; the
  default selector behavior remains unchanged.
- Archived experimental episodic memory, consolidation, attention, TSPL and
  detector-driven recovery, retaining internal model replay and RBTA checks.
- Corrected action selection under an RBTA candidate limit and stopped the
  partial-observation geometry baseline from using hidden walls or model scores.
