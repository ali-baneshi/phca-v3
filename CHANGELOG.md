# Changelog

Status: describes changes through `1e751c8` and accompanying changes; verified 2026-12-01.

## Unreleased

- Limited continuous support to Pendulum and removed the MuJoCo dependency.
- Isolated package builds from stale local build artifacts.
- Removed the unsupported asynchronous cycle and its transport types.
- Quarantined the separate opt-in confidence-gated selector.
- Quarantined the test-only trace collector.
- Quarantined unused adaptive-gating and calibration machinery.
- Added installable `phca run`, `bench`, and `replay` commands.
- Quarantined the Observatory, unused evaluation harnesses, and environment helpers.
- Made the NumPy MLP the default world model and NumPy the only core dependency.
- Made seeded CLI control independent of wall-clock resource estimates and
  distinguished goal attempts from repeated occupancy.
- Quarantined the non-default graph predictor and historical research artifacts.
