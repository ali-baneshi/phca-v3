"""Golden-run regression harness for the supported CLI path.

Each case runs the same code path as ``phca run`` (timing-independent resource
checks) and compares a per-cycle canonical record with a stored JSON file under
``python/tests/golden/``. Discrete fields must match exactly; prediction error
is compared with a tolerance because floating-point results can differ slightly
between NumPy builds.

Regenerate after an intentional behaviour change, and record why in
``docs/DECISIONS.md``::

    PHCA_REGENERATE_GOLDEN=1 PYTHONPATH=python python -m pytest python/tests/test_golden_runs.py
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any, Dict

import pytest

from phca import cli

GOLDEN_DIR = Path(os.environ.get("PHCA_GOLDEN_DIR", Path(__file__).resolve().parent / "golden"))
CYCLES = 60
RELOCATE_EVERY = 20
PE_REL_TOL = 1e-3
PE_ABS_TOL = 1e-4

CASES = [
    (size, seed, selector)
    for size in (5, 10)
    for seed in (0, 1)
    for selector in ("geometry", "learned")
]


def _canonical(size: int, seed: int, selector: str) -> Dict[str, Any]:
    _, history, latencies, attempts = cli._run_cycles(
        "grid", size, seed, selector, CYCLES, RELOCATE_EVERY,
    )
    return {
        "case": {"size": size, "seed": seed, "selector": selector,
                 "cycles": CYCLES, "relocate_goal_every": RELOCATE_EVERY},
        "actions": [int(m.action_taken) for m in history],
        "goal_reached": [bool(m.goal_reached) for m in history],
        "selector_modes": [str(m.selector_mode) for m in history],
        "rbta_actions": [str(m.rbta_action) for m in history],
        "violation_types": [dict(sorted(m.violations_by_type.items())) for m in history],
        "prediction_error": [float(m.prediction_error) for m in history],
        "goal_latencies": list(latencies),
        "attempts": attempts,
    }


def _path(size: int, seed: int, selector: str) -> Path:
    return GOLDEN_DIR / f"grid{size}_seed{seed}_{selector}.json"


@pytest.mark.parametrize("size,seed,selector", CASES)
def test_supported_run_matches_golden(size: int, seed: int, selector: str) -> None:
    actual = _canonical(size, seed, selector)
    path = _path(size, seed, selector)
    if os.environ.get("PHCA_REGENERATE_GOLDEN") == "1":
        GOLDEN_DIR.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(actual, indent=1, sort_keys=True) + "\n", encoding="utf-8")
        pytest.skip(f"regenerated {path.name}")
    assert path.is_file(), f"missing golden file {path}; regenerate deliberately"
    expected = json.loads(path.read_text(encoding="utf-8"))

    for key in ("case", "actions", "goal_reached", "selector_modes", "rbta_actions",
                "violation_types", "goal_latencies"):
        assert actual[key] == expected[key], f"{path.name}: {key} differs"

    legacy_attempts = [
        {key: attempt[key] for key in ("arrival_cycle", "cycles", "goal", "status")}
        for attempt in actual["attempts"]
    ]
    assert legacy_attempts == expected["attempts"], f"{path.name}: attempts differs"
    assert all({
        "goal_known_at_attempt_start", "goal_discovery_cycle", "position_changes",
        "stationary", "neutral_actions", "prediction_scored_before_arrival",
        "fallback_reasons",
    }.issubset(attempt) for attempt in actual["attempts"])

    for index, (got, want) in enumerate(zip(actual["prediction_error"],
                                           expected["prediction_error"])):
        assert math.isclose(got, want, rel_tol=PE_REL_TOL, abs_tol=PE_ABS_TOL), (
            f"{path.name}: prediction_error[{index}] {got} != {want}"
        )
