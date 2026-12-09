"""Unsupported historical modes should fail instead of silently changing a run."""

import pytest

from phca.core.cycle import CognitiveCycle
from phca.evaluation.interventions import InterventionConfig


@pytest.mark.parametrize("option", [
    "confidence_gated_selector", "adaptive_confidence_gating", "disable_planning_grid",
    "enable_attention", "enable_tspl", "enable_m3_write", "enable_consolidation",
])
def test_retired_options_are_rejected(option: str) -> None:
    with pytest.raises(TypeError, match=option):
        InterventionConfig(**{option: True})
    with pytest.raises(ValueError, match=option):
        InterventionConfig.from_ablation_dict({option: True})


def test_retired_noise_injection_is_rejected() -> None:
    with pytest.raises(TypeError, match="noise_profile"):
        CognitiveCycle.build_for_env(size=5, noise_profile="gaussian")
