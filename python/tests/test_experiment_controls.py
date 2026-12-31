"""Behavioral checks for reproducible selector comparisons."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from importlib.util import find_spec
from pathlib import Path

import numpy as np
import pytest

from phca import cli


def _run_cli(*args: str, pythonpath: str | None = None) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    if pythonpath is not None:
        env["PYTHONPATH"] = pythonpath
    env["MUJOCO_GL"] = "disabled"
    return subprocess.run(
        [sys.executable, "-m", "phca", *args],
        capture_output=True, text=True, env=env, check=False,
    )


def test_random_selector_uses_the_run_seed() -> None:
    def actions(seed: int) -> list[int]:
        _, history, _, _ = cli._run_cycles("grid", 5, seed, "random", 30, 0)
        return [item.action_taken for item in history]

    assert actions(7) == actions(7)
    assert actions(7) != actions(8)


def test_scrambling_changes_only_candidate_predictions(monkeypatch) -> None:
    def predictions(model_input: str):
        cycle = cli._build("grid", 5, 3, "learned", model_input=model_input)
        seen = []
        original = cycle._predicted_goal_alignment

        def record(predicted):
            seen.append(predicted.values.copy())
            return original(predicted)

        monkeypatch.setattr(cycle, "_predicted_goal_alignment", record)
        cycle.step()
        return cycle.last_prediction.values.copy(), seen

    normal, normal_candidates = predictions("normal")
    scrambled, scrambled_candidates = predictions("scrambled")
    assert np.array_equal(normal, scrambled)
    assert len(normal_candidates) == len(scrambled_candidates) > 0
    assert any(not np.array_equal(first, second)
               for first, second in zip(normal_candidates, scrambled_candidates))
    for first, second in zip(normal_candidates, scrambled_candidates):
        assert np.allclose(np.sort(first), np.sort(second))


def test_learning_switch_freezes_all_model_parameters() -> None:
    def changes(learning: str):
        cycle = cli._build("grid", 5, 4, "learned", learning=learning)
        names = ("w1", "b1", "w2", "b2", "w3", "b3")
        before = [getattr(cycle.gprime, name).copy() for name in names]
        history = [cycle.step() for _ in range(20)]
        after = [getattr(cycle.gprime, name) for name in names]
        return [not np.array_equal(first, second) for first, second in zip(before, after)], history

    frozen, history = changes("off")
    trained, _ = changes("on")
    assert not any(frozen)
    assert any(trained)
    assert any(item.prediction_error > 0 for item in history)


def test_learning_switch_is_recorded(tmp_path: Path) -> None:
    output = tmp_path / "result.json"
    result = _run_cli("run", "--cycles", "2", "--learning", "off", "--out", str(output))
    assert result.returncode == 0, result.stderr
    assert json.loads(output.read_text())["config"]["learning"] == "off"


@pytest.mark.parametrize("selector", ["geometry", "learned", "random"])
def test_grid_comparisons_keep_the_extrinsic_goal(selector: str) -> None:
    cycle = cli._build("grid", 5, 0, selector)
    goals = [cycle.step().drive_id for _ in range(12)]
    assert goals == [1] * 12


def test_partial_geometry_uses_observed_frontier_without_candidate_predictions(monkeypatch) -> None:
    cycle = cli._build("grid", 10, 0, "geometry", partial_obs_radius=1)
    cycle.step()
    cycle.env.agent_pos = (5, 5)
    cycle.env.goal_pos = (9, 9)
    cycle.env._goal_seen = False
    cycle.env._known_walls.fill(False)
    cycle.env._observed_cells.fill(False)
    cycle.env._reveal_around(cycle.env.agent_pos)
    cycle._rbta_action_candidate_limit = None
    predictions = []
    original_predict = cycle.engine.predict

    def record(*args, **kwargs):
        predictions.append(1)
        return original_predict(*args, **kwargs)

    monkeypatch.setattr(cycle.engine, "predict", record)
    assert cycle.env.get_goal_position() is None
    assert cycle._select_action() != cycle.env.stay_action
    assert predictions == []
    assert cycle.last_action_rationale["selector_mode"] == "geometry_frontier"


def test_partial_geometry_does_not_plan_around_unseen_walls() -> None:
    cycle = cli._build("grid", 10, 0, "geometry", partial_obs_radius=1)
    env = cycle.env
    env.grid.fill(env.EMPTY)
    env.agent_pos = (5, 5)
    env.goal_pos = (5, 8)
    env.grid[env.goal_pos] = env.GOAL
    env.grid[5, 7] = env.WALL
    env._known_walls.fill(False)
    env._observed_cells.fill(False)
    env._goal_seen = True
    env._reveal_around(env.agent_pos)

    assert not env._known_walls[5, 7]
    assert cycle._select_greedy_grid_action()[0] == 2


@pytest.mark.parametrize("seed", ["-1", "4294967296"])
def test_out_of_range_run_seed_is_a_usage_error(seed: str) -> None:
    result = _run_cli("run", "--seed", seed, "--cycles", "1")
    assert result.returncode == 2, result.stderr


@pytest.mark.parametrize("seed", ["-1", "4294967296"])
def test_out_of_range_bench_seed_is_a_usage_error(seed: str) -> None:
    result = _run_cli("bench", f"--seeds={seed}", "--sizes", "5", "--cycles", "1")
    assert result.returncode == 2, result.stderr


def test_maximum_supported_seed_runs() -> None:
    result = _run_cli("run", "--seed", "4294967295", "--cycles", "1")
    assert result.returncode == 0, result.stderr


def test_invalid_seed_range_is_rejected_before_expansion(monkeypatch) -> None:
    def unexpected_expansion(*args):
        raise AssertionError("invalid ranges must not be expanded")

    monkeypatch.setattr(cli, "range", unexpected_expansion, raising=False)
    with pytest.raises(cli.UsageError):
        cli._parse_int_list("0-4294967296", "--seeds")


def test_excessive_seed_range_is_a_usage_error() -> None:
    result = _run_cli("bench", "--seeds=0-10000", "--cycles", "1")
    assert result.returncode == 2, result.stderr


@pytest.mark.parametrize("flag,value", [
    ("--size", "5"),
    ("--selector", "geometry"),
    ("--tie-policy", "defer"),
    ("--model-input", "normal"),
    ("--partial-obs-radius", "2"),
    ("--relocate-goal-every", "0"),
])
def test_pendulum_rejects_explicit_grid_options(flag: str, value: str) -> None:
    result = _run_cli("run", "--env", "pendulum", "--cycles", "1", flag, value)
    assert result.returncode == 2, result.stderr


@pytest.mark.skipif(find_spec("gymnasium") is None, reason="Gymnasium is not installed")
def test_pendulum_does_not_require_mujoco(tmp_path: Path) -> None:
    blocker = tmp_path / "mujoco"
    blocker.mkdir()
    (blocker / "__init__.py").write_text('raise ImportError("blocked")\n')
    pythonpath = os.pathsep.join([str(tmp_path), str(Path(__file__).resolve().parents[1])])
    result = _run_cli("run", "--env", "pendulum", "--cycles", "2", pythonpath=pythonpath)
    assert result.returncode == 0, result.stderr
