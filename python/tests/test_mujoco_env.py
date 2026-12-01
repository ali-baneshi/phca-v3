"""Unit tests for the Pendulum environment wrapper."""

import numpy as np
import pytest

pytest.importorskip("gymnasium")

from phca.environments.mujoco_env import MuJoCoSimpleEnv


def test_pendulum_env_creation():
    """Pendulum environment has a 1-D continuous action space (Phase 6 / A3)."""
    env = MuJoCoSimpleEnv("Pendulum-v1", seed=42)
    # A3: Pendulum is now continuous (torque ∈ [-2,2], dim 1).
    assert env.action_space_size == 1
    assert env.get_state_dim() == 3
    from phca.config import ContinuousSpace
    assert isinstance(env.get_action_space(), ContinuousSpace)
    obs = env.reset()
    assert obs.shape == (3,)
    assert obs.dtype == np.float32

def test_environment_error_on_bad_name():
    """Unknown environment ID raises an error."""
    try:
        import gymnasium as gym
    except ImportError:
        gym = None
    if gym is not None:
        with pytest.raises((ValueError, gym.error.NameNotFound)):
            MuJoCoSimpleEnv("UnknownEnv-v0", seed=42)

def test_pendulum_continuous_action_names():
    env = MuJoCoSimpleEnv("Pendulum-v1", seed=42)
    assert env.get_action_names() == ["τ"]
    env.close()

