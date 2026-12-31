"""Fail-closed enforcement and finite resource reports."""

from dataclasses import asdict
import json

import numpy as np
import pytest

from phca.config import ResourceBounds
from phca.regulation.rbta_enforcer import EnforcerAction, RBTAEnforcer


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf, -1, 0.5, True, "1", None])
def test_invalid_sensor_count_does_not_hide_memory_fault(value) -> None:
    rbta = RBTAEnforcer({"A": ResourceBounds(None, 10, None)})
    violations, action = rbta.check_cycle({}, {"A": 11}, {}, {}, value)
    assert action == EnforcerAction.TERMINATE
    assert {fault.bound_type for fault in violations} == {"SENSOR", "MEM"}
    sensor = next(fault for fault in violations if fault.bound_type == "SENSOR")
    assert sensor.reason == "invalid_measurement"
    assert sensor.measured is None
    json.dumps([asdict(fault) for fault in violations], allow_nan=False)


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf, -1, 0.5, True, "1", 10**400])
def test_invalid_sensor_limit_is_rejected_before_use(value) -> None:
    rbta = RBTAEnforcer({})
    with pytest.raises(ValueError, match="asi_failure_limit"):
        rbta.asi_failure_limit = value
    assert rbta.asi_failure_limit == 5
    with pytest.raises(ValueError, match="asi_failure_limit"):
        rbta.check_cycle({}, {}, {}, {}, 1, asi_failure_limit=value)


def test_zero_sensor_override_for_small_environments_is_active() -> None:
    rbta = RBTAEnforcer({})
    faults, action = rbta.check_cycle({}, {}, {}, {}, np.int64(1), asi_failure_limit=0)
    assert action == EnforcerAction.INTERRUPT
    assert faults[0].bound_type == "SENSOR"


@pytest.mark.parametrize("value", [-1, True, "0.5", [1], np.array([1.0]), 10**400])
def test_malformed_active_scalar_cannot_suppress_other_checks(value) -> None:
    rbta = RBTAEnforcer({"A": ResourceBounds(1, 10, 1, 0.1), "B": ResourceBounds(None, 1, None)})
    readings = {"A": value}
    faults, action = rbta.check_cycle(readings, {**readings, "B": 2}, readings, readings, 0)
    assert action == EnforcerAction.TERMINATE
    assert {fault.bound_type for fault in faults if fault.module_id == "A"} == {
        "TIME", "MEM", "ENERGY", "ENTROPY",
    }
    assert all(fault.measured is None and fault.severity == 1.0
               for fault in faults if fault.module_id == "A")
    assert any(fault.module_id == "B" and fault.measured == 2 for fault in faults)
    json.dumps([asdict(fault) for fault in faults], allow_nan=False)


@pytest.mark.parametrize("value", ["1.0", True, np.array([1.0]), 10**400])
def test_thresholds_must_be_real_scalars(value) -> None:
    with pytest.raises(ValueError, match="B_mem"):
        ResourceBounds(1, value, 1)


def test_registration_snapshots_and_revalidates_caller_bounds() -> None:
    bounds = ResourceBounds(1, 10, 1)
    rbta = RBTAEnforcer({"A": bounds})
    rbta.update_bounds("B", bounds)
    bounds.B_time = np.nan
    faults, action = rbta.check_cycle({"A": 2, "B": 2}, {}, {}, {}, 0)
    assert action == EnforcerAction.INTERRUPT
    assert {fault.module_id for fault in faults} == {"A", "B"}
    with pytest.raises(ValueError, match="B_time"):
        rbta.update_bounds("A", bounds)
    with pytest.raises(ValueError, match="B_time"):
        RBTAEnforcer({"A": bounds})
    assert rbta.bounds_snapshot()["A"]["time"] == 1.0
    json.dumps(rbta.bounds_snapshot(), allow_nan=False)
