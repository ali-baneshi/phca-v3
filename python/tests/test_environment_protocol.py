"""Runtime contract tests for the supported GridWorld environment."""

import numpy as np
import pytest

from phca.config import DiscreteSpace
from phca.core.cycle import CognitiveCycle
from phca.environments.grid_world import GridWorld
from phca.environments.protocol import validate_environment


def test_bundled_environment_contracts():
    env = GridWorld(size=5, seed=42)
    action_space = validate_environment(env)
    assert action_space is not None
    assert env.get_state_dim() == len(env.get_observation())
    assert env.neutral_action() is not None


def test_environment_contract_reports_missing_capabilities():
    class IncompleteEnvironment:
        action_space_size = 2

    with pytest.raises(TypeError, match="get_action_names"):
        validate_environment(IncompleteEnvironment())


def test_environment_contract_rejects_action_dimension_mismatch():
    class MismatchedEnvironment:
        action_space_size = 2

        def get_action_names(self):
            return ["A", "B"]

        def get_action_space(self):
            return DiscreteSpace(n=3)

        def get_observation(self):
            return np.zeros(2, dtype=np.float32)

        def get_state_dim(self):
            return 2

        def reset(self, seed=None):
            return self.get_observation()

        def step(self, action):
            return self.get_observation(), 0.0, False, {}

    with pytest.raises(ValueError, match="action-space mismatch"):
        validate_environment(MismatchedEnvironment())


def test_build_for_env_rejects_state_dimension_override():
    with pytest.warns(DeprecationWarning):
        with pytest.raises(ValueError, match="does not match"):
            CognitiveCycle.build_for_env(size=5, state_dim=1)


def test_builder_rejects_invalid_noise_intensity():
    env = GridWorld(size=5, seed=42)
    with pytest.raises(ValueError, match="noise_intensity"):
        CognitiveCycle.build(env=env, noise_profile="gaussian", noise_intensity=1.5)


def test_removed_graph_world_model_has_a_clear_error():
    with pytest.raises(ValueError, match="graph world model.*removed"):
        CognitiveCycle.build_for_env(size=5, seed=0, use_mlp=False)


def test_unreachable_goal_does_not_report_success():
    env = GridWorld(size=5, obstacles=[(0, 1), (1, 0)], seed=0)
    env.grid[env.goal_pos] = env.EMPTY
    env.goal_pos = (0, 0)
    env.grid[env.goal_pos] = env.GOAL
    env.start_pos = env.agent_pos = (4, 4)
    cycle = CognitiveCycle.build(env=env)
    cycle.rbta.timing_independent = True

    metrics = [cycle.step() for _ in range(15)]

    assert not any(item.goal_reached for item in metrics)
    assert all(np.isfinite(item.prediction_error) for item in metrics)


def test_nan_observation_is_sanitized_before_cycle_processing(monkeypatch):
    env = GridWorld(size=5, obstacles=[], seed=0)
    cycle = CognitiveCycle.build(env=env)
    cycle.rbta.timing_independent = True
    observation = env.get_observation

    def invalid_observation():
        result = observation().copy()
        result[0] = np.nan
        return result

    monkeypatch.setattr(env, "get_observation", invalid_observation)
    metrics = cycle.step()

    assert cycle.sanitizer.failure_count[0] == 1
    assert np.isfinite(cycle.current_state.values).all()
    assert np.isfinite(metrics.prediction_error)
