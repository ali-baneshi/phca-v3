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


@pytest.mark.parametrize("warmup,independent", [(True, False), (False, True)])
def test_inactive_nested_checks_ignore_invalid_timing_only(warmup, independent) -> None:
    rbta = RBTAEnforcer({"A": ResourceBounds(1, 1, 1, 0.1), "G'": ResourceBounds(1, 1, 1)})
    rbta.timing_independent = independent
    tree = {
        "children": [{
            "type": "PARALLEL", "children": ["A", "G'"],
            "bounds": {"B_time": np.nan, "B_energy": np.inf},
        }],
        "bounds": ResourceBounds(1, None, 1),
    }
    faults, action = rbta.check_cycle(
        {"A": np.nan}, {"A": 1.1}, {"A": np.inf, "G'": 1.1}, {"A": 0}, 0,
        warmup=warmup, composition_tree=tree,
    )
    expected = {("A", "MEM"), ("A", "ENTROPY")}
    if independent:
        expected.add(("G'", "ENERGY"))
    assert {(fault.module_id, fault.bound_type) for fault in faults} == expected
    assert action == (EnforcerAction.TERMINATE if independent else EnforcerAction.INTERRUPT)


def test_disabled_dimension_ignores_leaves_but_keeps_bounded_descendants() -> None:
    tree = {
        "bounds": {"B_time": None},
        "children": ["A", {
            "id": "inner", "type": "PARALLEL", "children": ["B"],
            "bounds": {"B_energy": 1},
        }],
    }
    faults, action = RBTAEnforcer({}).check_cycle(
        {"A": None, "B": np.inf}, {}, {"A": np.nan, "B": 1.2}, {}, 0, composition_tree=tree,
    )
    assert action == EnforcerAction.INTERRUPT
    assert [(fault.module_id, fault.bound_type) for fault in faults] == [("composite:inner", "ENERGY")]
    assert faults[0].measured == pytest.approx(1.202)


def test_omitted_measurements_do_not_create_overhead_only_violations() -> None:
    tree = {"children": ["A", {"children": ["B"]}], "bounds": {"B_time": 0.0005}}
    rbta = RBTAEnforcer({})
    assert rbta.check_cycle({}, {}, {}, {}, 0, composition_tree=tree) == ([], EnforcerAction.CONTINUE)
    faults, action = rbta.check_cycle({"B": None}, {}, {}, {}, 0, composition_tree=tree)
    assert action == EnforcerAction.TERMINATE
    assert [(fault.module_id, fault.measured) for fault in faults] == [("B", None)]


@pytest.mark.parametrize("bad", [None, np.nan, -1, True, "1"])
def test_bad_leaf_reported_once_without_fabricating_parent_total(bad) -> None:
    rbta = RBTAEnforcer({"A": ResourceBounds(1, None, None)})
    tree = {
        "id": "outer", "children": [{"children": ["A"]}, "B"],
        "bounds": {"B_time": 1, "B_energy": 1},
    }
    faults, action = rbta.check_cycle(
        {"A": bad, "B": 2}, {}, {"A": 0.4, "B": 0.8}, {}, 0, composition_tree=tree,
    )
    assert action == EnforcerAction.TERMINATE
    assert [(fault.module_id, fault.bound_type) for fault in faults] == [
        ("A", "TIME"), ("composite:outer", "ENERGY"),
    ]
    assert faults[1].measured == pytest.approx(1.202)


def test_overflow_in_nested_sum_is_critical_and_serializable() -> None:
    tree = {
        "id": "outer", "children": [{"id": "inner", "children": ["A", "B"]}, "C"],
        "bounds": {"B_time": 10, "B_energy": 10},
    }
    readings = {"A": 1e308, "B": 1e308, "C": 1.0}
    faults, action = RBTAEnforcer({}).check_cycle(
        readings, {}, readings, {}, 0, composition_tree=tree,
    )
    assert action == EnforcerAction.TERMINATE
    json.dumps([asdict(fault) for fault in faults], allow_nan=False)
    assert [(fault.module_id, fault.bound_type) for fault in faults] == [
        ("composite:inner", "TIME"), ("composite:inner", "ENERGY"),
    ]
    assert all(fault.measured is None and fault.reason == "invalid_measurement" for fault in faults)


@pytest.mark.parametrize("bad", [True, "1", np.array([1.0]), -1, np.inf])
def test_composite_bounds_require_positive_real_scalars(bad) -> None:
    tree = {"children": ["A"], "bounds": {"B_time": bad, "B_energy": 1}}
    faults, action = RBTAEnforcer({}).check_cycle(
        {"A": 0.1}, {}, {"A": 1.1}, {}, 0, composition_tree=tree,
    )
    assert action == EnforcerAction.TERMINATE
    assert [(fault.bound_type, fault.reason) for fault in faults] == [
        ("TIME", "invalid_bound"), ("ENERGY", None),
    ]
    json.dumps([asdict(fault) for fault in faults], allow_nan=False)
