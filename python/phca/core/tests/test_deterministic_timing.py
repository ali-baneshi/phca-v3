from __future__ import annotations

from collections import Counter

from phca.config import ResourceBounds
from phca.core.cycle import CognitiveCycle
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


def test_real_time_clock_overrun_is_deterministic_and_carries_forward() -> None:
    clock = StepClock(step=0.060)
    cycle = CognitiveCycle.build_for_env(size=5, seed=42, clock=clock)
    cycle.rbta.update_bounds(
        "ASI", ResourceBounds(B_time=0.001, B_mem=100_000, B_energy=10.0, entropy_floor=0.0)
    )
    first = cycle.step()
    second = cycle.step()
    assert first.rbta_action in {"CONTINUE", "INTERRUPT", "TERMINATE"}
    assert second.rbta_action in {"INTERRUPT", "TERMINATE"}
    assert any(item.bound_type == "TIME" for item in cycle.last_violations)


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
