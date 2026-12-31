"""Numerical boundary and recovery tests for the supported model."""

from copy import deepcopy

import numpy as np
import pytest

from phca.config import StateVector
from phca.world_model.mlp import WorldModelMLP


def state(*values: float) -> StateVector:
    return StateVector(np.array(values, dtype=np.float32), np.ones(len(values), dtype=np.float32))


def assert_same_training_state(model: WorldModelMLP, reference: WorldModelMLP) -> None:
    for name in ("w1", "b1", "w2", "b2", "w3", "b3", "_v", "_replay_buffer",
                 "_replay_idx", "_last_input", "_last_activations", "_last_input_grad",
                 "_last_output_sens", "last_loss_components"):
        np.testing.assert_equal(getattr(model, name), getattr(reference, name), err_msg=name)
    np.testing.assert_equal(model.rng.get_state(), reference.rng.get_state())


@pytest.mark.parametrize(("initial_size", "capacity"), [(0, 3), (1, 3), (2, 2)])
def test_failed_learning_is_atomic_and_retry_matches_control(
    monkeypatch: pytest.MonkeyPatch, initial_size: int, capacity: int,
) -> None:
    model = WorldModelMLP(state_dim=3, action_dim=1, hidden_dim=4, batch_size=2,
                          train_steps=2, replay_capacity=capacity, seed=42)
    source = state(0.1, 0.2, 0.3)
    action = np.ones(1, dtype=np.float32)
    for index in range(initial_size):
        model.learn(source, action, state(index, 1 - index, 0), error=0.1)
    control = deepcopy(model)
    apply = model._apply_gradient
    calls = 0

    def fail_update(grad, lr):
        nonlocal calls
        calls += 1
        if calls == (2 if initial_size else 1):
            grad["gprime_b3"][0] = np.nan
        apply(grad, lr=lr)

    transition = (state(0.7, 0.2, 0.1), action, state(0, 0, 1))
    with monkeypatch.context() as patch:
        patch.setattr(model, "_apply_gradient", fail_update)
        with pytest.raises(ValueError, match="gradient"):
            model.learn(*transition, error=0.5)
    assert_same_training_state(model, control)
    model.learn(*transition, error=0.5)
    control.learn(*transition, error=0.5)
    assert_same_training_state(model, control)


@pytest.mark.parametrize("batch_size", [1, 64])
def test_large_finite_target_has_finite_loss(batch_size: int) -> None:
    model = WorldModelMLP(3, 1, 4, batch_size=batch_size, train_steps=1)
    target = state(1e25, 0, 0)
    with np.errstate(over="raise", invalid="raise"):
        model.learn(state(0.1, 0.2, 0.3), np.ones(1), target, error=1.0)
    expected = float(target.values[0]) ** 2 / 6
    assert model.last_loss_components["weighted_mse"] == pytest.approx(expected)


@pytest.mark.parametrize("batch_size", [1, 64])
def test_overflowing_gradient_is_rejected_before_clipping(batch_size: int) -> None:
    model = WorldModelMLP(3, 1, 4, batch_size=batch_size, train_steps=1)
    for weights in (model.w1, model.w2, model.w3):
        weights.fill(1.0)
    before = deepcopy(model)
    with pytest.raises(ValueError, match="non-finite"):
        model.learn(state(1e20, 0, 0), np.ones(1), state(0, 0, 0), error=1.0)
    assert_same_training_state(model, before)


def test_finite_large_predictions_retain_finite_uncertainty() -> None:
    model = WorldModelMLP(3, 1, 4)
    with np.errstate(over="raise", invalid="raise"):
        predicted, confidence = model.predict(state(1e25, 0, 0), np.ones(1))
    assert np.isfinite(predicted.values).all()
    assert 0 < confidence <= 1
    assert np.isfinite(model.uncertainty_snapshot()["per_dim_std"]).all()
    assert np.isfinite(model.uncertainty_snapshot()["mutual_info"])


def test_hidden_overflow_cannot_publish_a_prediction_or_update() -> None:
    model = WorldModelMLP(3, 1, 4)
    model.w1.fill(-10.0)
    model.predict(state(1, 0, 0), np.ones(1))
    before = deepcopy(model)
    huge = state(1e38, 0, 0)
    with pytest.raises(ValueError, match="non-finite"):
        model.predict(huge, np.ones(1))
    np.testing.assert_equal(model.uncertainty_snapshot(), before.uncertainty_snapshot())
    with pytest.raises(ValueError, match="non-finite"):
        model.learn(huge, np.ones(1), state(0, 0, 1), error=1.0)
    assert_same_training_state(model, before)


def test_update_checks_float32_storage_before_commit() -> None:
    model = WorldModelMLP(3, 1, 4, lr=1e50)
    before = deepcopy(model)
    with pytest.raises(ValueError, match="non-finite"):
        model.learn(state(1, 0, 0), np.ones(1), state(1, 0, 0), error=1.0)
    assert_same_training_state(model, before)
