"""Tie handling in the prediction-scored discrete selector.

When every candidate receives the same score, the model expresses no
preference. The historical implementation then returned the first candidate
evaluated (MOVE_N), which walked the agent into the north wall on most 10x10
cycles. These tests pin the explicit policies that replace that behaviour.
"""

from __future__ import annotations

import numpy as np
import pytest

from phca.core.cycle import CognitiveCycle
from phca.evaluation.interventions import InterventionConfig

MOVE_N = 0


def _learned_cycle(tie_policy: str, *, size: int = 10, seed: int = 0) -> CognitiveCycle:
    cycle = CognitiveCycle.build_for_env(
        size=size, seed=seed,
        interventions=InterventionConfig(
            disable_blended_scorer=False,
            tie_policy=tie_policy,
        ),
    )
    cycle.rbta.timing_independent = True
    return cycle


def _flat_scores(monkeypatch: pytest.MonkeyPatch, cycle: CognitiveCycle) -> None:
    """Make every candidate score identical so only the tie policy decides."""
    from phca.config import StateVector

    monkeypatch.setattr(cycle, "_compute_distance_gain", lambda action_idx: 0.5)
    monkeypatch.setattr(cycle, "_predicted_goal_alignment", lambda predicted: 0.5)
    monkeypatch.setattr(cycle, "_state_space_alignment", lambda predicted, target: 0.5)

    def constant_prediction(state, horizon=1):
        return (
            StateVector(values=state.values.copy(), precision=state.precision.copy(),
                        timestamp=state.timestamp),
            0.9,
        )

    monkeypatch.setattr(cycle.engine, "predict", constant_prediction)


def _place_agent_away_from_north_route(cycle: CognitiveCycle) -> None:
    """Put the goal directly east so the planner's action is not MOVE_N."""
    env = cycle.env
    env.grid[:, :] = env.EMPTY
    env.agent_pos = (5, 2)
    env.goal_pos = (5, 7)
    env.grid[env.goal_pos] = env.GOAL


def test_default_tie_policy_is_defer() -> None:
    assert InterventionConfig().tie_policy == "defer"


def test_unknown_tie_policy_is_rejected() -> None:
    with pytest.raises(ValueError, match="tie_policy"):
        InterventionConfig(tie_policy="lowest_index")


def test_flat_scores_defer_to_the_geometric_planner(monkeypatch) -> None:
    cycle = _learned_cycle("defer")
    cycle.step()
    _place_agent_away_from_north_route(cycle)
    _flat_scores(monkeypatch, cycle)

    planner_action, _, _ = cycle._select_greedy_grid_action()
    action = cycle._select_action()

    assert planner_action != MOVE_N
    assert action == planner_action
    tie = cycle.last_action_rationale["score_components"]["tie_break"]
    assert tie["policy"] == "defer"
    assert tie["tied_count"] == cycle.env.action_space_size


def test_flat_scores_do_not_default_to_the_first_candidate(monkeypatch) -> None:
    """Regression for the index-order artifact: MOVE_N must not win by position."""
    cycle = _learned_cycle("defer")
    cycle.step()
    _place_agent_away_from_north_route(cycle)
    _flat_scores(monkeypatch, cycle)

    assert cycle._select_action() != MOVE_N


def test_interrupt_uses_geometry_without_scoring_the_first_candidate(monkeypatch) -> None:
    cycle = _learned_cycle("defer")
    cycle.step()
    _place_agent_away_from_north_route(cycle)
    cycle._rbta_action_candidate_limit = 1
    predictions = []
    original_predict = cycle.engine.predict

    def record(*args, **kwargs):
        predictions.append(1)
        return original_predict(*args, **kwargs)

    monkeypatch.setattr(cycle.engine, "predict", record)
    assert cycle._select_action() == 2
    assert predictions == []
    assert cycle.last_action_rationale["selector_mode"] == "rbta_limited_fallback"


def test_interrupt_without_known_goal_uses_neutral_action(monkeypatch) -> None:
    cycle = _learned_cycle("defer")
    cycle.step()
    cycle._rbta_action_candidate_limit = 1
    cycle._task_lock = True
    monkeypatch.setattr(cycle.env, "get_goal_position", lambda: None)

    assert cycle._select_action() == cycle.env.stay_action
    assert cycle.last_action_rationale["selector_mode"] == "rbta_limited_fallback"


def test_random_tie_policy_is_seeded_and_stays_within_tied_candidates(monkeypatch) -> None:
    picks = []
    for _ in range(2):
        cycle = _learned_cycle("random")
        cycle.step()
        _place_agent_away_from_north_route(cycle)
        _flat_scores(monkeypatch, cycle)
        sequence = []
        for _ in range(12):
            action = cycle._select_action()
            tie = cycle.last_action_rationale["score_components"]["tie_break"]
            assert action in tie["tied_actions"]
            sequence.append(action)
            cycle.cycle_count += 1
        picks.append(sequence)

    assert picks[0] == picks[1], "random tie-breaking must be reproducible for a fixed seed"
    assert len(set(picks[0])) > 1, "random tie-breaking should not collapse to one action"


def test_random_ties_use_the_run_seed(monkeypatch) -> None:
    sequences = []
    for seed in (7, 8):
        cycle = _learned_cycle("random", seed=seed)
        cycle.step()
        _place_agent_away_from_north_route(cycle)
        _flat_scores(monkeypatch, cycle)
        sequence = []
        for _ in range(20):
            sequence.append(cycle._select_action())
            cycle.cycle_count += 1
        sequences.append(sequence)
    assert sequences[0] != sequences[1]


def test_first_policy_reproduces_historical_index_order(monkeypatch) -> None:
    cycle = _learned_cycle("first")
    cycle.step()
    _place_agent_away_from_north_route(cycle)
    _flat_scores(monkeypatch, cycle)

    assert cycle._select_action() == MOVE_N


def test_a_unique_best_score_is_not_affected_by_the_policy(monkeypatch) -> None:
    for policy in ("defer", "random", "first"):
        cycle = _learned_cycle(policy)
        cycle.step()
        _place_agent_away_from_north_route(cycle)
        _flat_scores(monkeypatch, cycle)
        monkeypatch.setattr(
            cycle, "_compute_distance_gain",
            lambda action_idx: 0.0 if action_idx == 3 else 0.5,
        )
        assert cycle._select_action() == 3, policy
        assert cycle.last_action_rationale["score_components"]["tie_break"]["tied_count"] == 1


def test_scramble_control_is_seeded_and_changes_candidate_predictions() -> None:
    """The null control must permute what the scorer sees, reproducibly.

    Final scores are not compared: in early cycles several drives score
    candidates without using the prediction at all, so scrambling can leave
    scores unchanged even when it works. Only the first cycle is compared with
    the unscrambled run, because after one learning step the two models have
    trained on different transitions and their predictions legitimately differ.
    """

    def scored_predictions(mode: str) -> list:
        cycle = CognitiveCycle.build_for_env(
            size=5, seed=0,
            interventions=InterventionConfig(
                disable_blended_scorer=False,
                prediction_mode=mode,
            ),
        )
        cycle.rbta.timing_independent = True
        seen: list = []
        original = cycle._predicted_goal_alignment

        def spy(predicted):
            seen.append(predicted.values.copy())
            return original(predicted)

        cycle._predicted_goal_alignment = spy
        cycle.step()
        return seen

    np.random.seed(12345)
    scrambled_a = scored_predictions("scramble")
    np.random.seed(999)
    scrambled_b = scored_predictions("scramble")
    normal = scored_predictions("normal")

    assert len(scrambled_a) == len(normal) > 0
    assert all(np.array_equal(a, b) for a, b in zip(scrambled_a, scrambled_b)), (
        "scrambling must not depend on the global numpy RNG"
    )
    assert not all(np.array_equal(a, b) for a, b in zip(scrambled_a, normal))
    for scrambled, original in zip(scrambled_a, normal):
        assert np.allclose(np.sort(scrambled), np.sort(original), atol=1e-5), (
            "scrambling must permute values, not change them"
        )
