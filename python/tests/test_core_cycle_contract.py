"""Observable behavior of the reference GridWorld cycle."""

import numpy as np
import pytest

from phca import cli
from phca.core.cycle import CognitiveCycle


@pytest.mark.parametrize("selector", ["geometry", "learned", "random"])
def test_cycle_records_actions_and_prediction_error(selector: str) -> None:
    cycle = cli._build("grid", 5, 0, selector)
    initial_weights = cycle.gprime.w1.copy()
    metrics = [cycle.step() for _ in range(30)]

    assert all(item.action_taken in range(5) for item in metrics)
    assert all(np.isfinite(item.prediction_error) for item in metrics)
    assert any(item.prediction_error > 0 for item in metrics)
    assert not np.array_equal(initial_weights, cycle.gprime.w1)
    assert cycle.gprime._replay_buffer
    assert cycle.last_action_rationale.get("selector_mode")
    if selector == "geometry":
        assert any(item.goal_reached for item in metrics)


@pytest.mark.parametrize("library_builder", [False, True])
def test_reference_learning_does_not_add_episodic_replay(monkeypatch, library_builder) -> None:
    cycle = (CognitiveCycle.build_for_env(size=5, seed=0) if library_builder
             else cli._build("grid", 5, 0, "geometry"))
    cycle.rbta.timing_independent = True
    calls = []

    def record(*args, **kwargs):
        calls.append((args, kwargs))
        return 0, []

    monkeypatch.setattr(cycle.gprime, "learn_m3_episodes", record, raising=False)
    for _ in range(30):
        cycle.step()

    assert cycle.gprime._replay_buffer
    assert calls == []


def test_reference_learning_uses_uniform_weights_without_tspl_bias() -> None:
    cycle = cli._build("grid", 5, 0, "geometry")
    for _ in range(12):
        cycle.step()

    assert np.allclose(cycle.gprime._attention_weights, 1.0)
    bias = getattr(cycle.gprime, "_tspl_bias", np.zeros(cycle.state_dim))
    assert np.count_nonzero(bias) == 0


def test_entropy_emergency_selects_a_neutral_action() -> None:
    cycle = cli._build("grid", 5, 0, "geometry")
    cycle._fallback_controller.consecutive_threshold = 1
    cycle.belief_entropies = {"test": 1.0}

    assert cycle._select_action() == cycle.env.stay_action
    assert cycle.last_action_rationale["selector_mode"] == "emergency_stop"
