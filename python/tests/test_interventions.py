"""Tests for the intervention options still supported by the cycle."""

import pytest

from phca.core.cycle import CognitiveCycle
from phca.evaluation.interventions import InterventionConfig


def test_confidence_gated_selector_is_not_a_supported_intervention():
    with pytest.raises(TypeError):
        InterventionConfig(confidence_gated_selector=True)


def test_retired_confidence_gate_config_is_not_silently_ignored():
    with pytest.raises(ValueError, match="confidence_gated"):
        InterventionConfig.from_ablation_dict({"confidence_gated_selector": True})


def test_cycle_does_not_accept_the_archived_trace_collector():
    with pytest.raises(TypeError):
        CognitiveCycle.build_for_env(size=5, seed=42, trace_collector=object())


@pytest.mark.parametrize("field", [
    "adaptive_confidence_gating", "agreement_gating",
    "before_blended_warmup_cycles", "calibration_probe_interval",
])
def test_retired_adaptive_gate_options_are_rejected(field):
    with pytest.raises(TypeError):
        InterventionConfig(**{field: False})
    with pytest.raises(ValueError, match=field):
        InterventionConfig.from_ablation_dict({field: False})


def test_no_prediction_intervention():
    cycle = CognitiveCycle.build_for_env(
        size=5, seed=42, use_mlp=True, use_continuous=True,
        interventions=InterventionConfig.no_prediction(),
    )
    for _ in range(20):
        cycle.step()
    assert len(cycle.metrics_history) == 20


def test_minimal_cycle_intervention():
    cycle = CognitiveCycle.build_for_env(
        size=5, seed=42,
        interventions=InterventionConfig.minimal(),
    )
    metrics = cycle.step()
    assert metrics.cycle_id == 0
    assert cycle.current_goal.drive_id == 1


def test_causal_fairness_disables_heuristics():
    config = InterventionConfig.from_ablation_dict({"enable_prediction": False}, causal_fair=True)
    assert config.disable_task_lock is True
    assert config.disable_planning_grid is True
    cycle = CognitiveCycle.build_for_env(
        size=5, seed=42, use_mlp=True,
        interventions=config,
    )
    assert cycle._task_lock is False
    assert cycle._planning_grid is None
