from __future__ import annotations

import copy

import numpy as np
import pytest

from phca.config import DriveID, GoalVector, ResourceBounds
from phca.core.cycle import CognitiveCycle
from phca.environments.grid_world import GridWorld
from phca.regulation.rbta_enforcer import EnforcerAction, RBTAEnforcer


def _cycle(seed: int = 0) -> CognitiveCycle:
    cycle = CognitiveCycle.build_for_env(size=5, seed=seed, obstacles=[])
    cycle.rbta.timing_independent = True
    return cycle


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
@pytest.mark.parametrize("field", ["B_time", "B_mem", "B_energy", "entropy_floor"])
def test_resource_bounds_reject_nonfinite_values(field: str, value: float) -> None:
    values = {"B_time": 1.0, "B_mem": 1.0, "B_energy": 1.0, "entropy_floor": 0.0}
    values[field] = value
    with pytest.raises(ValueError, match=field):
        ResourceBounds(**values)


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_rbta_invalid_active_measurement_fails_closed(value: float) -> None:
    rbta = RBTAEnforcer({"MOD": ResourceBounds(B_time=1.0, B_mem=10.0, B_energy=1.0)})
    violations, action = rbta.check_cycle(
        runtime_log={"MOD": value},
        memory_log={"MOD": 100.0},
        energy_log={"MOD": 2.0},
        belief_entropies={},
        sensor_failure_count=0,
    )
    assert action == EnforcerAction.TERMINATE
    assert {item.bound_type for item in violations} >= {"TIME", "MEM", "ENERGY"}
    assert all(np.isfinite(item.severity) for item in violations)
    assert any(item.reason == "invalid_measurement" for item in violations)


def test_rbta_missing_measurement_is_omitted_but_explicit_none_fails_closed() -> None:
    rbta = RBTAEnforcer({"MOD": ResourceBounds(B_time=1.0, B_mem=10.0, B_energy=1.0)})
    omitted, omitted_action = rbta.check_cycle(
        runtime_log={}, memory_log={}, energy_log={}, belief_entropies={},
        sensor_failure_count=0,
    )
    assert omitted == []
    assert omitted_action == EnforcerAction.CONTINUE

    invalid, invalid_action = rbta.check_cycle(
        runtime_log={"MOD": None}, memory_log={}, energy_log={},
        belief_entropies={}, sensor_failure_count=0,
    )
    assert invalid_action == EnforcerAction.TERMINATE
    assert invalid[0].reason == "invalid_measurement"


def test_rbta_independent_invalid_measurements_do_not_hide_other_faults() -> None:
    rbta = RBTAEnforcer({
        "MOD": ResourceBounds(B_time=1.0, B_mem=10.0, B_energy=1.0, entropy_floor=0.5),
    })
    violations, action = rbta.check_cycle(
        runtime_log={"MOD": np.nan},
        memory_log={"MOD": 100.0},
        energy_log={"MOD": np.inf},
        belief_entropies={"MOD": 0.0},
        sensor_failure_count=0,
    )
    assert action == EnforcerAction.TERMINATE
    assert {item.bound_type for item in violations} == {"TIME", "MEM", "ENERGY", "ENTROPY"}
    assert all(np.isfinite(item.severity) for item in violations)


def test_rbta_nested_composite_invalid_measurements_are_finite_and_reported() -> None:
    rbta = RBTAEnforcer({})
    tree = {
        "type": "SEQUENCE",
        "children": [
            "A",
            {
                "type": "PARALLEL",
                "children": ["B", "C"],
                "bounds": {"B_time": 1.0, "B_energy": 1.0},
            },
        ],
        "bounds": {"B_time": 10.0, "B_energy": 10.0},
    }
    violations, action = rbta.check_cycle(
        runtime_log={"A": np.nan, "B": 0.1, "C": 0.2},
        memory_log={},
        energy_log={"A": 0.1, "B": np.inf, "C": 0.2},
        belief_entropies={},
        sensor_failure_count=0,
        composition_tree=tree,
    )
    assert action == EnforcerAction.TERMINATE
    assert {item.module_id for item in violations} >= {"A", "B"}
    assert all(np.isfinite(item.severity) for item in violations)
    assert all(item.measured is None or np.isfinite(item.measured) for item in violations)
    assert all(item.allowed is None or np.isfinite(item.allowed) for item in violations)


def test_rbta_invalid_composite_bound_fails_closed() -> None:
    rbta = RBTAEnforcer({})
    violations, action = rbta.check_cycle(
        runtime_log={"A": 0.1},
        memory_log={},
        energy_log={"A": 0.1},
        belief_entropies={},
        sensor_failure_count=0,
        composition_tree={
            "type": "SEQUENCE",
            "children": ["A"],
            "bounds": {"B_time": np.nan},
        },
    )
    assert action == EnforcerAction.TERMINATE
    assert len(violations) == 1
    assert violations[0].reason == "invalid_bound"
    assert np.isfinite(violations[0].severity)


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_post_action_nonfinite_observation_skips_learning_and_recovers(
    monkeypatch: pytest.MonkeyPatch, value: float,
) -> None:
    cycle = _cycle()
    initial_weights = cycle.gprime.w1.copy()
    initial_replay = len(cycle.gprime._replay_buffer)
    original_step = cycle.env.step
    calls = 0

    def invalid_once(action):
        nonlocal calls
        calls += 1
        obs, reward, terminal, info = original_step(action)
        if calls == 1:
            obs = obs.copy()
            obs[0] = value
        return obs, reward, terminal, info

    monkeypatch.setattr(cycle.env, "step", invalid_once)
    first = cycle.step()
    assert first.prediction_error is None
    assert first.prediction_error_status == "missing"
    assert "invalid_post_action_observation" in first.failure_events
    assert len(cycle.gprime._replay_buffer) == initial_replay
    np.testing.assert_array_equal(cycle.gprime.w1, initial_weights)

    second = cycle.step()
    assert second.prediction_error is not None
    assert np.isfinite(second.prediction_error)
    assert len(cycle.gprime._replay_buffer) == initial_replay + 1
    assert np.isfinite(cycle.gprime.w1).all()


def test_invalid_post_action_shape_skips_learning(monkeypatch: pytest.MonkeyPatch) -> None:
    cycle = _cycle()
    original_step = cycle.env.step

    def wrong_shape(action):
        obs, reward, terminal, info = original_step(action)
        return obs[:-1], reward, terminal, info

    monkeypatch.setattr(cycle.env, "step", wrong_shape)
    metrics = cycle.step()
    assert metrics.prediction_error is None
    assert metrics.prediction_error_status == "missing"
    assert "invalid_post_action_observation" in metrics.failure_events
    assert len(cycle.gprime._replay_buffer) == 0


def test_invalid_prediction_output_is_rejected_at_model_boundary() -> None:
    cycle = _cycle()
    action = np.zeros(cycle.env.action_space_size, dtype=np.float32)
    state = cycle.current_state
    if state is None:
        cycle.step()
        state = cycle.current_state
    assert state is not None
    state_copy = copy.deepcopy(state)
    cycle.gprime.w1[0, 0] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        cycle.gprime.predict(state_copy, action)


def test_goal_vector_drive_names_cover_supported_ids() -> None:
    assert [GoalVector(i).drive_name for i in range(1, 7)] == [item.value for item in DriveID]
    assert GoalVector(99).drive_name == "unknown_drive_99"


def test_build_for_env_preserves_none_for_maze_generation() -> None:
    maze = CognitiveCycle.build_for_env(size=5, seed=0, maze=True, obstacles=None)
    empty = CognitiveCycle.build_for_env(size=5, seed=0, maze=True, obstacles=[])
    assert np.count_nonzero(maze.env.grid == maze.env.WALL) > 0
    assert np.count_nonzero(empty.env.grid == empty.env.WALL) == 0


def test_mdim_uses_previous_completed_prediction_error(monkeypatch: pytest.MonkeyPatch) -> None:
    cycle = _cycle()
    cycle.interventions.enable_mdim = True
    captured: list[float] = []
    original = cycle.mdim.generate_goal

    def capture(context):
        captured.append(context["prediction_error"])
        return original(context)

    monkeypatch.setattr(cycle.mdim, "generate_goal", capture)
    first = cycle.step()
    second = cycle.step()
    assert first.prediction_error is not None
    assert captured[0] == 0.0
    assert second.prediction_error is not None
    assert captured[1] == pytest.approx(first.prediction_error)
