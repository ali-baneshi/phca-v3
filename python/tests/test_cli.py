"""Behavioral tests for the `phca` command line surface."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from importlib.util import find_spec
from pathlib import Path

import pytest

_REPO = Path(__file__).resolve().parents[2]
_PYTHONPATH = str(_REPO / "python")


def _phca(*args: str) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    env["PYTHONPATH"] = _PYTHONPATH
    env["MUJOCO_GL"] = "disabled"
    return subprocess.run(
        [sys.executable, "-m", "phca", *args],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )


def _result(tmp_path: Path, name: str = "r.json") -> dict:
    path = tmp_path / name
    proc = _phca("run", "--cycles", "30", "--seed", "0", "--quiet", "--out", str(path))
    assert proc.returncode == 0, proc.stderr
    return json.loads(path.read_text())


class TestRun:
    def test_run_writes_result_with_documented_schema(self, tmp_path: Path) -> None:
        result = _result(tmp_path)
        assert result["schema"] == "phca.result.v5"
        assert result["command"] == "run"
        assert result["config"]["env"] == "grid"
        assert result["config"]["cycles"] == 30
        assert result["config"]["resource_policy"] == "timing-independent"
        assert result["config"]["tie_policy"] == "defer"
        assert set(result["environment"]) == {"phca", "python", "numpy", "platform"}
        summary = result["summary"]
        assert summary["cycles"] == 30
        assert sum(summary["action_counts"].values()) == 30
        assert sum(summary["selector_mode_counts"].values()) == 30
        assert summary["first_goal_cycle"] is not None
        assert summary["successes"] + summary["timeouts"] + summary["censored"] == (
            summary["attempts_total"]
        )
        assert sum(summary["violations_by_type"].values()) == summary["violations_total"]

    def test_run_is_deterministic_for_a_fixed_seed(self, tmp_path: Path) -> None:
        first = _result(tmp_path, "a.json")
        second = _result(tmp_path, "b.json")
        assert first["summary"] == second["summary"]
        assert first["config"] == second["config"]

    def test_demo_summary_is_byte_identical_for_a_fixed_seed(self) -> None:
        first = _phca("run", "--env", "grid", "--cycles", "100", "--seed", "0")
        second = _phca("run", "--env", "grid", "--cycles", "100", "--seed", "0")
        assert first.returncode == second.returncode == 0
        assert first.stdout == second.stdout

    def test_short_large_grid_run(self) -> None:
        proc = _phca("run", "--size", "20", "--cycles", "3", "--seed", "0")
        assert proc.returncode == 0, proc.stderr
        assert "size=20" in proc.stdout
        assert "cycles=3" in proc.stdout

    def test_large_grid_run_produces_a_summary(self) -> None:
        proc = _phca("run", "--env", "grid", "--size", "20", "--cycles", "5", "--seed", "0")
        assert proc.returncode == 0, proc.stderr
        assert "size=20" in proc.stdout
        assert "cycles=5" in proc.stdout

    def test_reentering_one_goal_does_not_count_as_another_attempt(self, monkeypatch) -> None:
        from types import SimpleNamespace

        from phca import cli

        class FakeCycle:
            def __init__(self):
                self.env = SimpleNamespace(goal_pos=(1, 1))
                self.last_action_rationale = {"selector_mode": "test"}
                self.states = iter([True, False, True, False])

            def step(self):
                return SimpleNamespace(goal_reached=next(self.states))

        monkeypatch.setattr(cli, "_build", lambda *args: FakeCycle())
        _, _, latencies, attempts = cli._run_cycles("grid", 5, 0, "geometry", 4, 0)
        assert latencies == [1]
        assert len(attempts) == 1
        assert attempts[0]["status"] == "success"

    def test_run_prints_a_human_summary_unless_quiet(self) -> None:
        loud = _phca("run", "--cycles", "8", "--seed", "0")
        assert loud.returncode == 0, loud.stderr
        assert "cycles" in loud.stdout
        assert "first goal" in loud.stdout.lower()
        assert "latency" not in loud.stdout.lower()
        assert "timing-independent" in loud.stdout
        assert "wall-clock time and time-derived energy are not checked" in loud.stdout

        quiet = _phca("run", "--cycles", "8", "--seed", "0", "--quiet")
        assert quiet.returncode == 0, quiet.stderr
        assert quiet.stdout.strip() == ""

    def test_violations_are_reported_by_type(self, tmp_path: Path) -> None:
        path = tmp_path / "relocate.json"
        proc = _phca("run", "--cycles", "60", "--seed", "0", "--relocate-goal-every", "25",
                     "--out", str(path))
        assert proc.returncode == 0, proc.stderr
        summary = json.loads(path.read_text())["summary"]
        assert summary["violations_total"] > 0
        assert set(summary["violations_by_type"]) == {"ENTROPY"}
        assert "ENTROPY" in proc.stdout

    def test_random_selector_is_a_seeded_control(self, tmp_path: Path) -> None:
        first = tmp_path / "a.json"
        second = tmp_path / "b.json"
        for path in (first, second):
            proc = _phca("run", "--cycles", "40", "--seed", "3", "--selector", "random",
                         "--quiet", "--out", str(path))
            assert proc.returncode == 0, proc.stderr
        a = json.loads(first.read_text())["summary"]
        b = json.loads(second.read_text())["summary"]
        assert a == b
        assert a["selector_mode_counts"] == {"uniform_random": 40}
        assert len(a["action_counts"]) > 1

    def test_partial_observability_is_selectable(self, tmp_path: Path) -> None:
        path = tmp_path / "partial.json"
        proc = _phca("run", "--size", "10", "--cycles", "20", "--seed", "0",
                     "--partial-obs-radius", "2", "--quiet", "--out", str(path))
        assert proc.returncode == 0, proc.stderr
        assert json.loads(path.read_text())["config"]["partial_obs_radius"] == 2

    def test_relocating_goals_records_one_latency_per_goal(self, tmp_path: Path) -> None:
        path = tmp_path / "relocate.json"
        proc = _phca(
            "run", "--cycles", "120", "--seed", "1", "--quiet",
            "--relocate-goal-every", "30", "--out", str(path),
        )
        assert proc.returncode == 0, proc.stderr
        summary = json.loads(path.read_text())["summary"]
        assert summary["goal_events"] >= 1
        assert len(summary["goal_latencies"]) == summary["goal_events"]

    def test_learned_selector_is_selectable_and_reported(self, tmp_path: Path) -> None:
        path = tmp_path / "learned.json"
        proc = _phca(
            "run", "--cycles", "15", "--seed", "0", "--quiet",
            "--selector", "learned", "--out", str(path),
        )
        assert proc.returncode == 0, proc.stderr
        result = json.loads(path.read_text())
        assert result["config"]["selector"] == "learned"
        assert "prediction_scored" in result["summary"]["selector_mode_counts"]

    def test_observability_fields_exclude_post_arrival_prediction_cycles(self) -> None:
        from phca import cli

        _, history, latencies, attempts = cli._run_cycles(
            "grid", 5, 0, "learned", 60, 20,
        )
        summary = cli._summarize(history, latencies, attempts)
        assert all({
            "goal_known_at_attempt_start", "goal_discovery_cycle", "position_changes",
            "stationary", "neutral_actions", "prediction_scored_before_arrival",
            "fallback_reasons",
        }.issubset(attempt) for attempt in attempts)
        assert summary["prediction_scored_decisions_before_first_arrival"] == sum(
            attempt["prediction_scored_before_arrival"] for attempt in attempts
        )
        assert summary["prediction_scored_decisions_before_first_arrival"] <= sum(
            1 for metric in history if metric.selector_mode == "prediction_scored"
        )

    def test_frontier_fallback_is_opt_in_for_learned_selector(self, tmp_path: Path) -> None:
        from phca import cli

        path = tmp_path / "frontier.json"
        proc = _phca(
            "run", "--cycles", "20", "--seed", "0", "--selector", "learned",
            "--frontier-fallback", "--quiet", "--out", str(path),
        )
        assert proc.returncode == 0, proc.stderr
        result = json.loads(path.read_text())
        assert result["config"]["frontier_fallback"] is True
        assert cli._interventions("learned", "defer", "normal", frontier_fallback=True).frontier_fallback is True
        assert cli._interventions("geometry", "defer", "normal", frontier_fallback=True).frontier_fallback is False


class TestArgumentValidation:
    @pytest.mark.parametrize(
        "args",
        [
            ["run", "--cycles", "0"],
            ["run", "--env", "lunar-lander"],
            ["run", "--selector", "oracle"],
            ["run", "--size", "7"],
            ["run", "--tie-policy", "lowest"],
            ["run", "--partial-obs-radius", "0"],
            ["run", "--env", "pendulum", "--selector", "learned"],
            ["bench", "--selectors", "geometry,oracle"],
            ["bench", "--seeds", "3-1"],
            ["bench", "--seeds", "0,0"],
        ],
    )
    def test_invalid_arguments_exit_2(self, args: list[str]) -> None:
        proc = _phca(*args)
        assert proc.returncode == 2, proc.stderr
        assert proc.stderr.strip()

    def test_missing_gymnasium_exits_3_with_install_hint(self, tmp_path: Path) -> None:
        env = os.environ.copy()
        env["PYTHONPATH"] = _PYTHONPATH
        env["MUJOCO_GL"] = "disabled"
        blocker = tmp_path / "block" / "gymnasium"
        blocker.mkdir(parents=True)
        (blocker / "__init__.py").write_text('raise ImportError("blocked")\n')
        env["PYTHONPATH"] = f"{blocker.parent}{os.pathsep}{_PYTHONPATH}"
        proc = subprocess.run(
            [sys.executable, "-m", "phca", "run", "--env", "pendulum", "--cycles", "2"],
            capture_output=True, text=True, env=env, check=False,
        )
        assert proc.returncode == 3, proc.stderr
        assert "phca[continuous]" in proc.stderr


class TestBench:
    def test_bench_compares_both_selectors_per_seed(self, tmp_path: Path) -> None:
        path = tmp_path / "bench.json"
        proc = _phca(
            "bench", "--sizes", "5", "--seeds", "0", "--cycles", "80",
            "--relocate-goal-every", "20", "--quiet", "--out", str(path),
        )
        assert proc.returncode == 0, proc.stderr
        rows = json.loads(path.read_text())["rows"]
        assert {row["selector"] for row in rows} == {"geometry", "learned"}
        for row in rows:
            assert row["size"] == 5
            assert row["attempts_total"] == 4
            assert row["successes"] + row["timeouts"] + row["censored"] == 4
            if row["selector"] == "geometry":
                assert row["goal_events"] >= 1
                assert row["mean_goal_latency"] is not None
            elif row["goal_events"] == 0:
                assert row["mean_goal_latency"] is None
        assert rows[0]["attempt_goals"] == rows[1]["attempt_goals"]

    def test_bench_prints_a_table_unless_quiet(self) -> None:
        proc = _phca("bench", "--sizes", "5", "--seeds", "0", "--cycles", "30",
                     "--relocate-goal-every", "25")
        assert proc.returncode == 0, proc.stderr
        assert "geometry" in proc.stdout
        assert "learned" in proc.stdout


class TestReplay:
    def test_replay_summarizes_a_result_file(self, tmp_path: Path) -> None:
        result_path = tmp_path / "r.json"
        _result(tmp_path)
        proc = _phca("replay", "--session", str(result_path))
        assert proc.returncode == 0, proc.stderr
        assert "selector" in proc.stdout.lower()

    def test_missing_session_file_exits_2(self, tmp_path: Path) -> None:
        proc = _phca("replay", "--session", str(tmp_path / "nope.json"))
        assert proc.returncode == 2
        assert "not found" in proc.stderr.lower()

    def test_malformed_session_file_exits_2(self, tmp_path: Path) -> None:
        bad = tmp_path / "bad.json"
        bad.write_text("{not json")
        proc = _phca("replay", "--session", str(bad))
        assert proc.returncode == 2
        assert "json" in proc.stderr.lower()

    @pytest.mark.parametrize("payload", [[], {"schema": "phca.result.v2", "command": "run"},
                                         {"schema": "phca.result.v2", "value": float("nan")}])
    def test_invalid_session_structure_exits_2(self, tmp_path: Path, payload) -> None:
        path = tmp_path / "invalid.json"
        path.write_text(json.dumps(payload))
        proc = _phca("replay", "--session", str(path))
        assert proc.returncode == 2
        assert "unexpected failure" not in proc.stderr

    def test_legacy_result_is_labeled(self, tmp_path: Path) -> None:
        path = tmp_path / "legacy.json"
        result = _result(tmp_path)
        result["schema"] = "phca.result.v1"
        path.write_text(json.dumps(result))
        proc = _phca("replay", "--session", str(path))
        assert proc.returncode == 0, proc.stderr
        assert "legacy" in proc.stdout.lower()

    def test_replay_states_that_it_does_not_execute(self, tmp_path: Path) -> None:
        _result(tmp_path)
        proc = _phca("replay", "--session", str(tmp_path / "r.json"))
        assert proc.returncode == 0, proc.stderr
        assert "not re-executed" in proc.stdout

    def test_v2_result_without_new_fields_still_replays(self, tmp_path: Path) -> None:
        result = _result(tmp_path)
        result["schema"] = "phca.result.v2"
        result.pop("environment")
        for key in ("violations_by_type", "tied_score_cycles", "successes", "timeouts",
                    "censored", "attempts_total"):
            result["summary"].pop(key)
        for key in ("tie_policy", "model_input", "partial_obs_radius"):
            result["config"].pop(key)
        path = tmp_path / "v2.json"
        path.write_text(json.dumps(result))
        proc = _phca("replay", "--session", str(path))
        assert proc.returncode == 0, proc.stderr
        assert "phca.result.v2" in proc.stdout

    def test_v3_result_still_replays(self, tmp_path: Path) -> None:
        result = _result(tmp_path)
        result["schema"] = "phca.result.v3"
        result["config"].pop("learning")
        path = tmp_path / "v3.json"
        path.write_text(json.dumps(result))
        proc = _phca("replay", "--session", str(path))
        assert proc.returncode == 0, proc.stderr
        assert "phca.result.v3" in proc.stdout


def test_cli_import_loads_no_gui_or_graph_stack() -> None:
    env = os.environ.copy()
    env["PYTHONPATH"] = _PYTHONPATH
    proc = subprocess.run(
        [sys.executable, "-c",
         "import sys, phca.cli\n"
         "bad = [m for m in ('PyQt5', 'matplotlib', 'pgmpy', 'torch') if m in sys.modules]\n"
         "assert not bad, bad\n"],
        capture_output=True, text=True, env=env, check=False,
    )
    assert proc.returncode == 0, proc.stderr


class TestReplacedHarnessGuarantees:
    """Coverage that used to live in script-level tests (benchmark.py,
    reproduce.py, test_benchmark_harness.py), restated against the CLI."""

    def test_trace_records_selector_evidence(self, tmp_path: Path) -> None:
        from phca.core.cycle import CognitiveCycle
        from phca.evaluation.trace import TraceCollector, summarize_action_selection

        trace = TraceCollector(capacity=64)
        cycle = CognitiveCycle.build_for_env(size=5, seed=0, trace_collector=trace)
        for _ in range(6):
            cycle.step()
        records = trace.snapshot()
        assert len(records) == 6
        summary = summarize_action_selection(records)
        assert summary["n_records"] == 6
        assert summary["rationale_coverage"] == 1.0
        assert records[0].selector_mode

    def test_result_file_round_trips_through_replay(self, tmp_path: Path) -> None:
        path = tmp_path / "r.json"
        _result(tmp_path)
        payload = json.loads(path.read_text())
        assert payload["summary"]["goal_latencies"]
        assert all(lat >= 1 for lat in payload["summary"]["goal_latencies"])
        proc = _phca("replay", "--session", str(path))
        assert proc.returncode == 0, proc.stderr
        assert payload["schema"] in proc.stdout

    def test_wrong_schema_is_rejected(self, tmp_path: Path) -> None:
        bad = tmp_path / "old.json"
        bad.write_text(json.dumps({"schema": "phca.result.v0", "command": "run"}))
        proc = _phca("replay", "--session", str(bad))
        assert proc.returncode == 2
        assert "schema" in proc.stderr.lower()

    def test_bench_selector_choice_is_actually_different(self, tmp_path: Path) -> None:
        path = tmp_path / "bench.json"
        proc = _phca(
            "bench", "--sizes", "5", "--seeds", "0", "--cycles", "60",
            "--relocate-goal-every", "20", "--quiet", "--out", str(path),
        )
        assert proc.returncode == 0, proc.stderr
        rows = {r["selector"]: r for r in json.loads(path.read_text())["rows"]}
        assert "pure_geometry_ablation" in rows["geometry"]["selector_mode_counts"]
        assert "prediction_scored" in rows["learned"]["selector_mode_counts"]

    def test_bench_pairs_selectors_against_geometry(self, tmp_path: Path) -> None:
        path = tmp_path / "bench.json"
        proc = _phca(
            "bench", "--sizes", "5", "--seeds", "0-2", "--selectors", "geometry,random",
            "--cycles", "50", "--relocate-goal-every", "25", "--quiet", "--out", str(path),
        )
        assert proc.returncode == 0, proc.stderr
        result = json.loads(path.read_text())
        assert result["config"]["seeds"] == [0, 1, 2]
        rows = result["rows"]
        assert len(rows) == 6
        by_seed: dict = {}
        for row in rows:
            by_seed.setdefault(row["seed"], []).append(row)
        for pair in by_seed.values():
            assert pair[0]["attempt_goals"] == pair[1]["attempt_goals"]
        aggregate = {entry["selector"]: entry for entry in result["aggregate"]}
        assert "paired_vs_geometry" not in aggregate["geometry"]
        paired = aggregate["random"]["paired_vs_geometry"]
        geometry = {row["seed"]: row["successes"] for row in rows if row["selector"] == "geometry"}
        expected = sum(row["successes"] - geometry[row["seed"]]
                       for row in rows if row["selector"] == "random") / 3
        assert paired["mean_success_difference"] == round(expected, 4)
        low, high = paired["ci95"]
        assert low <= paired["mean_success_difference"] <= high

    def test_bench_output_is_deterministic(self, tmp_path: Path) -> None:
        outputs = []
        for name in ("a.json", "b.json"):
            path = tmp_path / name
            proc = _phca("bench", "--sizes", "5", "--seeds", "0,1", "--selectors",
                         "geometry,learned,random", "--cycles", "30", "--quiet",
                         "--out", str(path))
            assert proc.returncode == 0, proc.stderr
            payload = json.loads(path.read_text())
            outputs.append((payload["rows"], payload["aggregate"]))
        assert outputs[0] == outputs[1]


@pytest.mark.skipif(find_spec("gymnasium") is None, reason="Gymnasium is not installed")
def test_pendulum_summary_omits_grid_concepts() -> None:
    proc = _phca("run", "--env", "pendulum", "--cycles", "3", "--seed", "0")
    assert proc.returncode == 0, proc.stderr
    assert "env=pendulum" in proc.stdout
    for grid_only in ("size=", "selector=", "first goal", "attempts", "tied scores"):
        assert grid_only not in proc.stdout
