"""Tests for the intervention options still supported by the cycle."""

from phca.core.cycle import CognitiveCycle
from phca.evaluation.interventions import InterventionConfig
from phca.evaluation.trace import TraceCollector


def test_no_prediction_intervention():
    trace = TraceCollector()
    cycle = CognitiveCycle.build_for_env(
        size=5, seed=42, use_mlp=False, use_continuous=True,
        interventions=InterventionConfig.no_prediction(),
        trace_collector=trace,
    )
    for _ in range(20):
        cycle.step()
    assert len(trace) == 20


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
        size=5, seed=42, use_mlp=False,
        interventions=config,
    )
    assert cycle._task_lock is False
    assert cycle._planning_grid is None
