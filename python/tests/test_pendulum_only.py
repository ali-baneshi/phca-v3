"""Contract for the single optional continuous environment."""

import pytest

pytest.importorskip("gymnasium")

@pytest.mark.parametrize("name", ["Reacher-v5", "InvertedPendulum-v5"])
def test_other_continuous_environments_are_rejected(name):
    from phca.environments.mujoco_env import MuJoCoSimpleEnv

    with pytest.raises(ValueError, match="Pendulum-v1"):
        MuJoCoSimpleEnv(name)


def test_pendulum_caches_observations_and_has_a_neutral_action():
    import numpy as np

    from phca.environments.mujoco_env import MuJoCoSimpleEnv

    env = MuJoCoSimpleEnv(seed=42)
    try:
        observation = env.reset()
        np.testing.assert_array_equal(env.get_observation(), observation)
        action = env.neutral_action()
        np.testing.assert_array_equal(action, [0.0])
        observation, reward, terminal, info = env.step(action)
        np.testing.assert_array_equal(env.get_observation(), observation)
        assert np.all(np.isfinite(observation))
        assert isinstance(reward, float)
        assert isinstance(terminal, bool)
        assert isinstance(info["goal_reached"], bool)
    finally:
        env.close()
