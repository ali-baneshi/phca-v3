# attic/

Status: quarantine ledger through `1e751c8` and accompanying changes; verified 2026-12-01.

Quarantined code, scripts, tests, and documents removed during minimization.
Everything here is tracked so history and context remain browsable, but none of
it is part of the product.

**Inert by configuration:**

- `pytest.ini` — `norecursedirs` includes `attic`.
- `pyproject.toml` — packages are discovered only under `python/`; ruff
  `extend-exclude` includes `attic`.
- `.dockerignore` — `attic/` is excluded from images.

Nothing outside `attic/` may import from it. Restoring an item means moving it
back with `git mv` and re-adding its dependencies and tests.

## Ledger

| Path | Why removed | Replacement | Commit |
|---|---|---|---|
| `python/phca/monitoring/` (164 files, 22,171 LOC incl. tests) | PyQt5 Observatory, JSONL session store, dashboards. 49% of production code; not on any cognitive code path | `CycleObserver` protocol in `phca.core.cycle` (`on_cycle(cycle, metrics)`) | `6049956` |
| `scripts/phca_observatory.py`, `phca_observatory_supervisor.py`, `phca_multi_observatory.py`, `phca_replay.py`, `phca_query.py`, `phca_visualise.py`, `camera_probe.py`, `camera_probe_qt.py` | GUI, replay, and camera front-ends for monitoring | `phca` CLI | `6049956` |
| `scripts/nightly_stress.py`, `scripts/nightly_anomaly_gate.py` | Depend on monitoring retention/anomaly modules | Removed from `make nightly` | `6049956` |
| `python/tests/test_observatory_export.py` | Tested GUI frame JSON serialization, not cycle behavior | — | `6049956` |
| `python/phca/world_model/ensemble.py`, `hybrid.py`, `tests/test_ensemble.py` | Reachable only via `prediction_mode="ensemble"`/`"deep_ensemble"`; no script, experiment, or default path used them | `WorldModelMLP` | `37628d8` |
| `python/phca/evaluation/continual/`, `runner.py`, `result_schema.py`, `metrics/{emergence,forgetting,interaction,phi_iq,synergy}.py` | Legacy evaluation harnesses and composite metrics | CLI runs and selector comparison | `319341c` |
| `python/phca/evaluation/tests/{test_aggregate,test_interventions,test_metric_alignment,test_metrics}.py` | Tests of quarantined evaluation code | Still-supported intervention tests restored under `python/tests/` | `319341c` |
| `python/benchmarks/`, `python/tests/{test_benchmark_harness,test_forgetting,test_reproduce}.py` | Script-level benchmarks and their tests | CLI run, bench and replay tests | `319341c` |
| Additional benchmark, validation, profiling and experiment scripts under `scripts/` | Loose front ends and harnesses superseded by CLI or quarantined evaluation code | `phca run`, `phca bench`, `phca replay` | `319341c` |
| `python/tests/test_maturation.py` (`TestTrackPhiIQHonesty`) | Test of quarantined forgetting metric | Historical test retained in attic | `319341c` (restored in this commit) |
| `python/tests/test_static_contracts.py` (`test_benchmark_level4_calls_on_task_boundary`) | Static test of quarantined benchmark script | Historical test retained in attic | `319341c` (restored in this commit) |
| `python/phca/core/tests/test_cycle.py` (`test_build_deep_ensemble_prediction_mode`) | Test of quarantined ensemble model | Historical test retained in attic | `37628d8` (restored in this commit) |
| `python/phca/environments/{bandit_env,eval_protocol,slow_wrapper}.py`, `python/phca/memory/migrations/` | Unused outside historical harnesses and tests | GridWorld and its environment protocol | `779a367` |
| `python/tests/test_environment_protocol.py` | Original contract test includes quarantined environments | GridWorld and general contract checks remain active | `779a367` |
| `docs/`, original `DECISIONS.md`, `DOCUMENTATION_MAP.md`, and historical root status/specification documents | Superseded documentation describes removed systems and inconsistent claims | Current README and `docs/` | `ca998a8` |
| `logs/`, `results/`, `experiments/`, `research/`, `Diagrams/` | Tracked historical outputs and materials not needed by supported paths; ignored local logs are untouched | Reproducible CLI output and current documentation | `2659eda` |
| `scripts/phca_causal_eval.py`, `python/tests/test_causal_eval.py` | Standalone historical harness and its exclusive tests are outside the supported CLI; its gate used different metrics | CLI selector comparison; no claim of causal equivalence | `9b02fbb` |
| `python/phca/evaluation/metrics/`, `baselines/{greedy,random_agent,search}.py` | Statistics and standalone baselines were used only by historical evaluation; the retained cycle still calls BFS | Minimal BFS helper and CLI attempt summaries | `5821cdd` |
| `python/phca/world_model/{graph,gaussian}.py`, their tests, `python/tests/test_grid_rbta_bounds.py`, and original mixed-purpose tests marked `before_graph_cut` | Experimental graph predictor and exclusive tests are outside the CLI; mixed-purpose behavior tests now exercise the supported predictor | NumPy MLP and retained CLI and cycle tests | `e742d7b` |
| `python/phca/environments/mujoco_env.before_pendulum_only.py`, `python/tests/{test_mujoco_env,test_cycle_with_mujoco,test_continuous_actions}.py`, `python/tests/test_cli.before_pendulum_only.py` | Original multi-environment wrapper and mixed tests include retired Reacher and InvertedPendulum paths | Pendulum adapter and retained supported-path tests | `f460c0f` |
| `python/phca/core/cycle.before_async_cut.py`, `python/phca/config.before_async_cut.py`, `python/phca/core/tests/test_cycle.before_async_cut.py` | Experimental asynchronous cycle, transport types, and their mixed-purpose tests | Synchronous cycle and retained behavior tests | `dad4878` |
| `python/phca/core/cycle.before_confidence_gate_cut.py`, `python/phca/evaluation/interventions.before_confidence_gate_cut.py`, `python/phca/core/tests/test_confidence_gated_selection.py`, `python/tests/test_interventions.before_confidence_gate_cut.py` | Unused opt-in confidence-gated selector and its exclusive tests | Supported geometry and experimental prediction-scored selectors | `7fd5269` |
| `python/phca/evaluation/trace.py`, `python/phca/core/cycle.before_trace_cut.py`, `python/phca/evaluation/__init__.before_trace_cut.py`, and mixed tests marked `before_trace_cut` | Trace collector was only used by tests, not the CLI | CLI summaries and cycle observers | `2dc11d1` |
| `python/phca/core/cycle.before_adaptive_gate_cut.py`, `python/phca/evaluation/interventions.before_adaptive_gate_cut.py`, `python/phca/cli.before_adaptive_gate_cut.py`, and mixed tests marked `before_adaptive_gate_cut` | Adaptive and agreement gates and calibration probes were not used for either CLI selector | Explicit geometry or prediction-scored selection | This commit; hash recorded in follow-up |
