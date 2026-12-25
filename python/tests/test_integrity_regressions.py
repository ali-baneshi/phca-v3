from __future__ import annotations

import copy

import numpy as np
import pytest

from phca.config import DriveID, GoalVector, ResourceBounds, StateVector
from phca.core.cycle import CognitiveCycle
from phca.regulation.rbta_enforcer import EnforcerAction, RBTAEnforcer
from phca.prediction.error_unit import PredictionErrorUnit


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


def test_invalid_post_action_overflow_is_rejected_before_float32_learning(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cycle = _cycle()
    original_step = cycle.env.step

    def overflow(action):
        obs, reward, terminal, info = original_step(action)
        return obs.astype(np.float64) + 1e40, reward, terminal, info

    monkeypatch.setattr(cycle.env, "step", overflow)
    metrics = cycle.step()
    assert metrics.prediction_error is None
    assert metrics.prediction_error_reason == "float32_overflow"
    assert len(cycle.gprime._replay_buffer) == 0


def test_entirely_invalid_and_multiple_nonfinite_observations_are_rejected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cycle = _cycle()
    original_step = cycle.env.step
    calls = 0

    def invalid_observation(action):
        nonlocal calls
        calls += 1
        obs, reward, terminal, info = original_step(action)
        obs = obs.astype(np.float64, copy=True)
        if calls == 1:
            obs[:] = np.nan
        else:
            obs[0] = np.nan
            obs[1] = np.inf
        return obs, reward, terminal, info

    monkeypatch.setattr(cycle.env, "step", invalid_observation)
    first = cycle.step()
    second = cycle.step()
    assert first.prediction_error_reason == "nonfinite_observation"
    assert second.prediction_error_reason == "nonfinite_observation"
    assert len(cycle.gprime._replay_buffer) == 0


def test_repeated_invalid_transitions_enter_and_recover_safe_mode(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cycle = _cycle()
    original_step = cycle.env.step
    calls = 0

    def three_invalid_then_valid(action):
        nonlocal calls
        calls += 1
        obs, reward, terminal, info = original_step(action)
        if calls <= 3:
            obs = obs.astype(np.float64, copy=True)
            obs[0] = np.nan
        return obs, reward, terminal, info

    monkeypatch.setattr(cycle.env, "step", three_invalid_then_valid)
    invalid_metrics = [cycle.step() for _ in range(3)]
    assert all(item.prediction_error is None for item in invalid_metrics)
    assert cycle._post_action_safe_mode is True
    recovered = cycle.step()
    assert recovered.prediction_error is not None
    assert recovered.prediction_error_status == "measured"
    assert cycle._post_action_safe_mode is False
    assert cycle._invalid_transition_count == 0


def test_invalid_transition_with_learning_disabled_stays_missing_and_unlearned(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from phca.evaluation.interventions import InterventionConfig

    cycle = CognitiveCycle.build_for_env(
        size=5, seed=0,
        interventions=InterventionConfig(enable_gprime_learn=False),
    )
    cycle.rbta.timing_independent = True
    original_step = cycle.env.step

    def invalid(action):
        obs, reward, terminal, info = original_step(action)
        obs = obs.copy()
        obs[0] = np.inf
        return obs, reward, terminal, info

    monkeypatch.setattr(cycle.env, "step", invalid)
    metrics = cycle.step()
    assert metrics.prediction_error is None
    assert metrics.prediction_error_reason == "nonfinite_observation"
    assert len(cycle.gprime._replay_buffer) == 0


def test_invalid_transition_after_replay_accumulation_preserves_model_state(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cycle = _cycle()
    cycle.step()
    replay_before = len(cycle.gprime._replay_buffer)
    weights_before = cycle.gprime.w1.copy()
    original_step = cycle.env.step

    def invalid(action):
        obs, reward, terminal, info = original_step(action)
        obs = obs.copy()
        obs[0] = -np.inf
        return obs, reward, terminal, info

    monkeypatch.setattr(cycle.env, "step", invalid)
    metrics = cycle.step()
    assert metrics.prediction_error is None
    assert len(cycle.gprime._replay_buffer) == replay_before
    np.testing.assert_array_equal(cycle.gprime.w1, weights_before)


def test_direct_model_boundaries_reject_invalid_action_target_and_overflow() -> None:
    cycle = _cycle()
    cycle.step()
    state = cycle.current_state
    assert state is not None
    action = np.zeros(cycle.env.action_space_size, dtype=np.float32)
    target = StateVector(
        values=np.full(cycle.state_dim, np.nan, dtype=np.float32),
        precision=np.ones(cycle.state_dim, dtype=np.float32),
    )
    replay_before = len(cycle.gprime._replay_buffer)
    with pytest.raises(ValueError, match="target contains non-finite"):
        cycle.gprime.learn(state, action, target, error=1.0)
    with pytest.raises(ValueError, match="action has an unexpected shape"):
        cycle.gprime.predict(state, np.zeros(1, dtype=np.float32))
    overflow_state = StateVector(
        values=np.full(cycle.state_dim, 1e40, dtype=np.float64),
        precision=np.ones(cycle.state_dim, dtype=np.float32),
    )
    with pytest.raises(ValueError, match="input contains non-finite"):
        cycle.gprime.predict(overflow_state, action)
    assert len(cycle.gprime._replay_buffer) == replay_before


def test_prediction_error_unit_rejects_invalid_inputs() -> None:
    peu = PredictionErrorUnit()
    values = np.zeros(3, dtype=np.float32)
    state = StateVector(values=values, precision=np.ones(3, dtype=np.float32))
    invalid = StateVector(values=np.array([np.nan, 0.0, 0.0], dtype=np.float32),
                          precision=np.ones(3, dtype=np.float32))
    with pytest.raises(ValueError, match="inputs must be finite"):
        peu.compute_precision_weighted(invalid, state, state.precision)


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
