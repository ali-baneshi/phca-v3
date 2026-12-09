"""Retired B5 detector checks from test_at_goal_escape.py."""

from phca.resilience.detector import FailureDetector
from phca.resilience.types import CycleSnapshot


def test_b5_suppressed_when_at_goal_geometry():
    det = FailureDetector()
    snap = CycleSnapshot(
        cycle_id=100,
        recent_confidences=[0.995] * 20,
        recent_actions=[4] * 20,
        extra={"goal_reached": True, "selector_mode": "pure_geometry_ablation"},
    )
    assert det._detect_b5(snap) == []


def test_b5_still_fires_off_goal():
    det = FailureDetector()
    snap = CycleSnapshot(
        cycle_id=100,
        recent_confidences=[0.995] * 20,
        recent_actions=[4] * 20,
        extra={"goal_reached": False, "selector_mode": "pure_geometry_ablation"},
    )
    events = det._detect_b5(snap)
    assert len(events) == 1
    assert events[0].mode_id == "B5"
