"""Integration tests for CognitiveCycle with Gymnasium Pendulum."""

import numpy as np
import pytest

pytest.importorskip("gymnasium")

from phca.core.cycle import CognitiveCycle


def test_build_for_mujoco_pendulum():
    """build_for_mujoco creates a correctly-configured cycle for Pendulum.

    Phase 6 / A3: Pendulum is now continuous (1-D torque), so
    action_space_size == 1 and the space is ContinuousSpace.
    """
    cycle = CognitiveCycle.build_for_mujoco(
        "Pendulum-v1", seed=42, use_mlp=True,
    )
    assert cycle.env.action_space_size == 1
    assert cycle.state_dim == 3
    assert cycle._is_continuous is True
    from phca.config import ContinuousSpace
    assert isinstance(cycle.action_space, ContinuousSpace)

def test_multi_cycle_pendulum():
    """Run 10 Pendulum cycles and verify all produce valid metrics."""
    cycle = CognitiveCycle.build_for_mujoco(
        "Pendulum-v1", seed=42, use_mlp=True,
    )
    for i in range(10):
        metrics = cycle.step()
        assert metrics.cycle_id == i
        assert metrics.latency_ms > 0
        assert np.isfinite(metrics.prediction_error)

