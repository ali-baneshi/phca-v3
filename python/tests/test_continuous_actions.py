"""Tests for Pendulum's continuous-action path and discrete GridWorld."""

import numpy as np
import pytest

pytest.importorskip("gymnasium")

from phca.config import ContinuousSpace, DiscreteSpace
from phca.core.cycle import CognitiveCycle
from phca.environments.mujoco_env import MuJoCoSimpleEnv


def test_pendulum_action_space_continuous():
    """Pendulum-v1 action space is ContinuousSpace([-2,2], dim=1)."""
    env = MuJoCoSimpleEnv("Pendulum-v1", seed=42)
    sp = env.get_action_space()
    assert isinstance(sp, ContinuousSpace)
    assert sp.dim == 1
    assert env.action_space_size == 1
    np.testing.assert_allclose(sp.low, [-2.0])
    np.testing.assert_allclose(sp.high, [2.0])

def test_pendulum_get_goal_reference():
    """Pendulum goal reference is the upright state [cos=1, sin=0, ang_vel=0]."""
    env = MuJoCoSimpleEnv("Pendulum-v1", seed=42)
    ref = env.get_goal_reference()
    assert ref is not None
    ref = np.asarray(ref, dtype=np.float32)
    assert ref.shape == (3,)
    np.testing.assert_allclose(ref, [1.0, 0.0, 0.0])
    assert np.all(np.isfinite(ref))

def test_cycle_pendulum_continuous_step_no_nan():
    """A Pendulum continuous cycle steps without NaN and reports continuous action."""
    cycle = CognitiveCycle.build_for_mujoco("Pendulum-v1", seed=42, use_mlp=True)
    assert cycle._is_continuous is True
    for _ in range(20):
        m = cycle.step()
        assert np.isfinite(m.prediction_error)
        assert m.action_taken == -1
        assert m.action_name == "continuous"
        assert m.violations_count == 0, "RBTA violation on continuous cycle"
    cycle.env.close()

def test_mujoco_action_bound_override_matches_ci_headroom():
    """MuJoCo builder widens ACTION time and energy bounds for MPC on CI."""
    cycle = CognitiveCycle.build_for_mujoco("Pendulum-v1", seed=42, use_mlp=True)
    bounds = cycle.rbta._bounds["ACTION"]
    assert bounds.B_time == pytest.approx(0.080)
    assert bounds.B_energy == pytest.approx(4.0)
    cycle.env.close()

def test_mujoco_env_bound_override_matches_ci_headroom():
    """MuJoCo builder sets ENV bounds for physics step variance on CI."""
    cycle = CognitiveCycle.build_for_mujoco("Pendulum-v1", seed=42, use_mlp=True)
    bounds = cycle.rbta._bounds["ENV"]
    assert bounds.B_time == pytest.approx(0.250)
    assert bounds.B_energy == pytest.approx(12.5)
    cycle.env.close()

def test_mujoco_env_step_timing_recorded():
    """env.step() is timed separately from action_selection (D-131)."""
    cycle = CognitiveCycle.build_for_mujoco("Pendulum-v1", seed=42, use_mlp=True)
    for _ in range(5):
        m = cycle.step()
        assert "env_step" in m.module_timings
        assert m.module_timings["env_step"] >= 0.0
    cycle.env.close()

def test_continuous_action_within_bounds():
    """The continuous action selector returns an action within [low, high]."""
    cycle = CognitiveCycle.build_for_mujoco("Pendulum-v1", seed=42, use_mlp=True)
    cycle.step()  # initialise current_state
    a = cycle._select_action()
    assert isinstance(a, np.ndarray)
    assert a.shape == (1,)
    sp = cycle.action_space
    assert np.all(a >= sp.low - 1e-6)
    assert np.all(a <= sp.high + 1e-6)
    assert np.all(np.isfinite(a))
    cycle.env.close()

def test_discrete_gridworld_unchanged():
    """GridWorld still uses the discrete int-action path (regression guard)."""
    cycle = CognitiveCycle.build_for_env(size=5, seed=42, use_continuous=True, use_mlp=True)
    assert cycle._is_continuous is False
    assert isinstance(cycle.action_space, DiscreteSpace)
    m = cycle.step()
    assert m.action_taken >= 0  # int action index, not -1
    assert m.action_name in ("MOVE_N", "MOVE_S", "MOVE_E", "MOVE_W", "STAY")
    assert np.isfinite(m.prediction_error)

