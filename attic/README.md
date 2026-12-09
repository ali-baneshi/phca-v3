# attic/

Quarantined code, scripts, tests, and documents removed during minimization.
The retained files are historical material, not part of the product. Some large
historical artifacts have been removed from the checkout and can be recovered
from Git as described below.

**Inert by configuration:**

- `pytest.ini` — `norecursedirs` includes `attic`.
- `pyproject.toml` — packages are discovered only under `python/`; ruff
  `extend-exclude` includes `attic`.
- `.dockerignore` — `attic/` is excluded from images.

Nothing outside `attic/` may import from it. Restoration requires the original
integration and dependencies as well as its tests; recovery pointers below
identify their historical context.

## v0.2 additions (2026-12-02)

Archived while reducing the supported surface. Each entry names what was
removed, why, and how to recover the code.

| Path | Why removed | Replacement | Recovery |
|---|---|---|---|
| `python/phca/core/cycle_async_methods.py` | Experimental threaded action/learning loops; no entry point enabled them and one test set `_async_mode` directly | The synchronous `step()` loop | Removed in the same commit as this row; `git show <sha>^:python/phca/core/cycle.py` |
| `python/phca/core/tests/test_cycle_async_only.py` | Tested only the archived threads | — | Same commit |

## Reference-scope removals (2026-12-09)

| Path | Why removed | Replacement and recovery |
|---|---|---|
| `python/phca/asi/noise_injector.py`, `python/phca/asi/tests/test_noise_injector.py`, `python/tests/test_noise_legacy_builder.py` | Sensor-noise simulation was a library-only experimental option with no supported CLI condition | Sensor sanitization remains. For the original integration in the cycle and its mixed obstacle/noise test, use `git show 1e9d590:python/phca/core/cycle.py` and `git show 1e9d590:python/phca/core/tests/test_cycle.py`; restoring the feature also requires its builder arguments. |
| `python/phca/core/confidence_gating_excerpts.txt`, `python/phca/core/tests/test_confidence_gated_selection.py` | The opt-in and adaptive confidence gates, agreement fallback, and calibration probes are not part of the supported comparisons | Geometry, random, and prediction-scored selectors remain. Excerpts and tests are inert; recover the complete implementation and its intervention options from `1e9d590` if needed. |
| `python/phca/memory/m3_episodic.py`, `python/phca/consolidation/`, their exclusive tests, `python/phca/core/episodic_replay_excerpts.txt` | Episodic storage, semantic consolidation, prioritized and successful-trajectory replay, and related recovery exceed the reference scope | The MLP keeps its internal replay buffer. This intentionally changes learning, memory-based planning, and direct library APIs. The archive includes focused mixed-test excerpts; recover their complete context from `1e9d590` in Git. |
| `python/phca/attention/`, `python/phca/learning/`, `python/phca/resilience/`, their exclusive tests, and `python/phca/core/attention_tspl_recovery_excerpts.txt` | Attention-weighted learning, TSPL bias updates, detector-driven recovery and failure cascades exceeded the supported reference comparison | The predictor uses uniform weights, RBTA checks and entropy-triggered neutral actions remain. Their training, signals and direct APIs change; see the original cycle and mixed tests at `1e9d590`. The fallback controller no longer receives detector events from the cycle. |
| `reproduce_manifest.json`, `benchmarks/async_vs_sync_validation.json` | Historical manifest refers to removed scripts and requirements; the async comparison covers an archived cycle | Kept as historical evidence only. Current verification uses `scripts/gate.sh` and the measurements in `docs/MEASUREMENTS.md`. |

Five `*_before_graph_cut.py` test snapshots were removed from the checkout
after comparing each byte-for-byte with its original at `e742d7b^`. Recover a
snapshot, for example, with `git show e742d7b^:python/phca/core/tests/test_cycle.py`.

Two large, tracked historical MuJoCo observatory traces were also removed from
the checkout. Neither is used by the supported tests or current measurements;
their original bytes are still present at `1e9d590`:

| Historical path under `attic/` | Bytes | SHA-256 |
|---|---:|---|
| `logs/long_runs/cartpole_multiagent_4000/20260804_103629/timeseries.jsonl` | 35,641,499 | `9af015982c533679d1c35bfee26f76d6a68e0bba0cbfa1c4ea5cc38f3d2e89ed` |
| `logs/long_runs/reacher_5000/20260804_104309/timeseries.jsonl` | 5,739,540 | `af37066d9b77444c7da2f42053c8d8eefd60d95ff1ccebabeec756b2dc2ded5b` |

For example, recover the first into a temporary file without changing the
checkout:

```sh
git show 1e9d590:attic/logs/long_runs/cartpole_multiagent_4000/20260804_103629/timeseries.jsonl > /tmp/phca-cartpole-timeseries.jsonl
```

This reduces checkout storage by 41,381,039 bytes; it does not reduce Git
history. A source export or shallow clone without that revision cannot recover
the traces without obtaining the history. Other historical logs and diagrams
remain here, and ignored local data is untouched.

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
| `python/phca/world_model/{graph,gaussian}.py`, their tests, `python/tests/test_grid_rbta_bounds.py`, and original mixed-purpose tests | Experimental graph predictor and exclusive tests are outside the CLI; mixed-purpose behavior tests now exercise the supported predictor | NumPy MLP and retained CLI and cycle tests; the former `before_graph_cut` snapshots are recoverable from Git as described above | `e742d7b` |
