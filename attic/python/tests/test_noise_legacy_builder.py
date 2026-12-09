"""Historical validation for the archived sensor-noise option."""

import pytest

from phca.core.cycle import CognitiveCycle
from phca.environments.grid_world import GridWorld


def test_builder_rejects_invalid_noise_intensity():
    env = GridWorld(size=5, seed=42)
    with pytest.raises(ValueError, match="noise_intensity"):
        CognitiveCycle.build(env=env, noise_profile="gaussian", noise_intensity=1.5)
