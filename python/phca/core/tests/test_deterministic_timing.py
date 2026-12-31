from __future__ import annotations

from collections import Counter

import pytest

from phca.config import ResourceBounds
from phca.core.cycle import ENERGY_NORM_FLOPS, CognitiveCycle
from phca.evaluation.interventions import InterventionConfig
from phca.regulation.rbta_enforcer import EnforcerAction, RBTAEnforcer


class StepClock:
    def __init__(self, step: float = 0.001) -> None:
        self.value = 0.0
        self.step = step

    def __call__(self) -> float:
        current = self.value
        self.value += self.step
        return current


def test_geometry_selector_identity_is_independent_of_wall_clock() -> None:
    clock = StepClock(step=0.060)
    cycle = CognitiveCycle.build_for_env(size=5, seed=42, clock=clock)
    cycle.rbta.timing_independent = True
    modes = Counter()
    for _ in range(20):
        cycle.step()
        modes[cycle.last_action_rationale["selector_mode"]] += 1
    assert modes["pure_geometry_ablation"] == 20
    assert all(item.rbta_action == "CONTINUE" for item in cycle.metrics_history)


@pytest.mark.parametrize("timing_independent", [False, True])
@pytest.mark.parametrize(("geometry", "mode"), [
    (True, "pure_geometry_ablation"),
    (False, "prediction_scored"),
])
def test_single_perception_overrun_and_recovery(
    monkeypatch: pytest.MonkeyPatch, timing_independent: bool, geometry: bool, mode: str,
) -> None:
    clock = StepClock(step=0.0)
    cycle = CognitiveCycle.build_for_env(
        size=5, seed=42, clock=clock,
        interventions=InterventionConfig(disable_blended_scorer=geometry),
    )
    cycle.rbta.timing_independent = timing_independent
    sanitize = cycle.sanitizer.sanitize

    def delayed_once(raw):
        if cycle.cycle_count == 2:
            clock.value += 0.060
        return sanitize(raw)

    monkeypatch.setattr(cycle.sanitizer, "sanitize", delayed_once)
    results = []
    for _ in range(5):
        metrics = cycle.step()
        results.append((metrics.rbta_action, cycle.last_action_rationale["selector_mode"],
                        metrics.prediction_error_reason))
        if metrics.cycle_id == 2:
            assert metrics.module_timings["sanitize"] == pytest.approx(60.0)
            assert metrics.violations_by_type == ({} if timing_independent else {"TIME": 1})
        if results[-1][1] == "discrete_safe_mode":
            assert metrics.action_taken == cycle.env.stay_action
            assert metrics.prediction_error is None

    normal = ("CONTINUE", mode, None)
    if timing_independent:
        assert results == [normal] * 5
    else:
        assert results == [
            normal, normal,
            ("TERMINATE", "discrete_safe_mode", "resource_feedback_skipped"),
            ("CONTINUE", "discrete_safe_mode", "resource_feedback_skipped"),
            normal,
        ]


def test_timing_independent_mode_omits_time_but_keeps_memory_checks() -> None:
    rbta = RBTAEnforcer({
        "MOD": ResourceBounds(B_time=0.001, B_mem=10.0, B_energy=1.0),
    })
    rbta.timing_independent = True
    violations, action = rbta.check_cycle(
        runtime_log={"MOD": 10.0},
        memory_log={"MOD": 11.0},
        energy_log={"MOD": 100.0},
        belief_entropies={},
        sensor_failure_count=0,
    )
    assert action == EnforcerAction.INTERRUPT
    assert {item.bound_type for item in violations} == {"MEM"}


@pytest.mark.parametrize("clock_step", [0.0, 0.060])
def test_minimal_cycle_enforces_operation_energy_on_both_clocks(
    monkeypatch: pytest.MonkeyPatch, clock_step: float,
) -> None:
    cycle = CognitiveCycle.build_for_env(
        size=5, seed=42, clock=StepClock(clock_step), interventions=InterventionConfig.minimal(),
    )
    cycle.rbta.timing_independent = True
    monkeypatch.setattr(cycle, "_compute_cycle_flops", lambda: 2 * ENERGY_NORM_FLOPS)
    cycle.rbta.update_bounds("G'", ResourceBounds(None, None, 0.25, None))
    assert "ENERGY" not in cycle.step().violations_by_type
    metrics = cycle.step()
    assert metrics.rbta_action == "TERMINATE"
    assert metrics.prediction_error_reason == "resource_feedback_skipped"
    assert metrics.violations_by_type["ENERGY"] == 1
    assert cycle.energy_log["G'"] == 2.0
