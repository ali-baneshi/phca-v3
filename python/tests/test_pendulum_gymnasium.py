from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("gymnasium")

from phca.config import ContinuousSpace
from phca.core.cycle import CognitiveCycle
from phca.environments.mujoco_env import MuJoCoSimpleEnv


def test_pendulum_runs_with_gymnasium_without_mujoco() -> None:
    env = MuJoCoSimpleEnv("Pendulum-v1", seed=42)
    assert isinstance(env.get_action_space(), ContinuousSpace)
    cycle = CognitiveCycle.build(env=env, seed=42, use_continuous=True)
    cycle.rbta.timing_independent = True
    metrics = cycle.step()
    assert metrics.action_name == "continuous"
    assert metrics.prediction_error is not None
    assert np.isfinite(metrics.prediction_error)
    env.close()


def test_pendulum_invalid_post_action_observation_skips_learning(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    env = MuJoCoSimpleEnv("Pendulum-v1", seed=42)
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
    env.close()
