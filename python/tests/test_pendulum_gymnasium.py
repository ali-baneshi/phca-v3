from __future__ import annotations

from importlib.util import find_spec

import numpy as np
import pytest

from phca.config import ContinuousSpace
from phca.core.cycle import CognitiveCycle

pytestmark = pytest.mark.skipif(find_spec("gymnasium") is None, reason="Gymnasium is not installed")


@pytest.fixture
def pendulum():
    from phca.environments.mujoco_env import MuJoCoSimpleEnv

    env = MuJoCoSimpleEnv("Pendulum-v1", seed=42)
    try:
        yield env
    finally:
        env.close()


def test_pendulum_runs_with_gymnasium_without_mujoco(pendulum) -> None:
    env = pendulum
    assert isinstance(env.get_action_space(), ContinuousSpace)
    cycle = CognitiveCycle.build(env=env, seed=42, use_continuous=True)
    cycle.rbta.timing_independent = True
    metrics = cycle.step()
    assert metrics.action_name == "continuous"
    assert metrics.prediction_error is not None
    assert np.isfinite(metrics.prediction_error)


def test_pendulum_invalid_post_action_observation_skips_learning(
    pendulum, monkeypatch: pytest.MonkeyPatch,
) -> None:
    env = pendulum
    cycle = CognitiveCycle.build(env=env, seed=42, use_continuous=True)
    cycle.rbta.timing_independent = True
    original_step = env.step

    def invalid(action):
        obs, reward, terminal, info = original_step(action)
        obs = obs.astype(np.float64, copy=True)
        obs[0] = np.nan
        return obs, reward, terminal, info

    monkeypatch.setattr(env, "step", invalid)
    metrics = cycle.step()
    assert metrics.prediction_error is None
    assert metrics.prediction_error_reason == "nonfinite_observation"
    assert len(cycle.gprime._replay_buffer) == 0


@pytest.mark.parametrize(("bad_obs", "reason"), [
    ([1.0, np.nan, 0.0], "nonfinite_observation"),
    ([np.inf, 0.0, 0.0], "nonfinite_observation"),
    ([-np.inf, 0.0, 0.0], "nonfinite_observation"),
    ([1e40, 0.0, 0.0], "float32_overflow"),
    ([1.0, 0.0], "unexpected_observation_shape"),
])
def test_invalid_gym_step_cannot_create_a_target_or_a_stale_source(
    pendulum, monkeypatch: pytest.MonkeyPatch, bad_obs, reason,
) -> None:
    cycle = CognitiveCycle.build(env=pendulum, seed=42, use_continuous=True)
    cycle.rbta.timing_independent = True
    previous = cycle.step().prediction_error
    assert previous is not None
    last_valid = pendulum.get_observation().copy()
    model = cycle.gprime
    weights = {name: getattr(model, name).copy() for name in ("w1", "b1", "w2", "b2", "w3", "b3")}
    velocities = {name: value.copy() for name, value in model._v.items()}
    original = pendulum._env.step
    raw = np.array(bad_obs)

    def invalid_step(action):
        _, reward, terminated, truncated, info = original(action)
        return raw, reward, terminated, truncated, info

    with monkeypatch.context() as patch, np.errstate(over="raise", invalid="raise"):
        patch.setattr(pendulum._env, "step", invalid_step)
        rejected = cycle.step()

    assert rejected.prediction_error is None
    assert rejected.prediction_error_reason == reason
    assert "invalid_post_action_observation" in rejected.failure_events
    assert not rejected.goal_reached
    assert rejected.action_name == "continuous"
    np.testing.assert_array_equal(raw, bad_obs)
    np.testing.assert_array_equal(pendulum.get_observation(), last_valid)

    refreshed = cycle.step()
    assert refreshed.prediction_error is None
    assert refreshed.prediction_error_reason == "stale_learning_state"
    assert cycle._last_prediction_error == previous
    assert len(model._replay_buffer) == model._replay_idx == 1
    for name, expected in weights.items():
        np.testing.assert_array_equal(getattr(model, name), expected)
    for name, expected in velocities.items():
        np.testing.assert_array_equal(model._v[name], expected)

    fresh_source = pendulum.get_observation().copy()
    assert cycle.step().prediction_error is not None
    assert len(model._replay_buffer) == 2
    np.testing.assert_array_equal(model._replay_buffer[-1][0][:3], fresh_source)


def test_invalid_terminal_observation_does_not_taint_reset(
    pendulum, monkeypatch: pytest.MonkeyPatch,
) -> None:
    cycle = CognitiveCycle.build(env=pendulum, seed=42, use_continuous=True)
    cycle.rbta.timing_independent = True
    with monkeypatch.context() as patch:
        patch.setattr(pendulum._env, "step", lambda action: (
            np.full(3, np.nan), -2.5, False, True, {},
        ))
        rejected = cycle.step()
    assert rejected.prediction_error_reason == "nonfinite_observation"
    assert cycle._last_step_reward == -2.5
    assert cycle._episode_index == 1
    assert cycle.step().prediction_error is not None
    assert len(cycle.gprime._replay_buffer) == 1


def test_invalid_reset_cannot_replace_the_cached_observation(
    pendulum, monkeypatch: pytest.MonkeyPatch,
) -> None:
    before = pendulum.get_observation().copy()
    monkeypatch.setattr(pendulum._env, "reset", lambda **kwargs: (np.full(3, np.inf), {}))
    with pytest.raises(ValueError, match="nonfinite_observation"):
        pendulum.reset()
    np.testing.assert_array_equal(pendulum.get_observation(), before)
    assert pendulum.observation_stale
