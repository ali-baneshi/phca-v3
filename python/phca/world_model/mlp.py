"""NumPy feedforward world model for GridWorld and continuous states.

The model predicts the next state from a state and an action, trains using
gradient updates and bounded replay, and estimates confidence from Monte Carlo
dropout variance. Layer sizes depend on configuration.
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from phca.config import DEFAULT_MODULE_BOUNDS, ResourceBounds, StateVector


_EPS = 1e-8


@contextmanager
def _checked_math():
    """Report numerical faults through the model's ValueError boundary."""
    with np.errstate(over="raise", invalid="raise", divide="raise", under="ignore"):
        try:
            yield
        except FloatingPointError as exc:
            raise ValueError(f"non-finite world-model calculation: {exc}") from exc


def _half_mse(prediction: np.ndarray, target: np.ndarray) -> float:
    """Keep normal rounding; widen before subtraction if the reduction overflows."""
    with np.errstate(over="ignore", invalid="ignore"):
        loss = float(0.5 * np.mean((prediction - target) ** 2))
    if not np.isfinite(loss):
        residual = np.subtract(prediction, target, dtype=np.float64)
        loss = float(0.5 * np.mean(residual ** 2))
    if not np.isfinite(loss):
        raise ValueError("non-finite world-model loss")
    return loss


def _check_forward(*layers: np.ndarray) -> None:
    if not all(np.isfinite(layer).all() for layer in layers):
        raise ValueError("world-model forward pass contains non-finite values")


def _clip_gradients(gradients: tuple[np.ndarray, ...]) -> None:
    for gradient in gradients:
        if not np.isfinite(gradient).all():
            raise ValueError("non-finite gradient before clipping")
        np.clip(gradient, -1.0, 1.0, out=gradient)


def estimate_mlp_memory_bytes(
    state_dim: int,
    action_dim: int,
    hidden_dim: int = 128,
    replay_capacity: int = 2000,
) -> int:
    """Estimate G' MLP footprint: weight matrices + experience replay buffer."""
    params = ((state_dim + action_dim) * hidden_dim + hidden_dim * hidden_dim
              + hidden_dim * state_dim + 2 * hidden_dim + state_dim) * 4
    replay = replay_capacity * ((state_dim + action_dim) + state_dim) * 4
    return max(10_000, int(params + replay))


REF_STATE_DIM = 84  # 5×5 grid reference for RBTA scaling


def estimate_mlp_gprime_time_bound(
    state_dim: int,
    base_time: float = 0.080,
    ref_dim: int = REF_STATE_DIM,
) -> float:
    """Scale G' time bound linearly with state_dim (MLP learn cost grows with sd)."""
    return base_time * max(1.0, state_dim / ref_dim)


def grid_floor(state_dim: int, ref_dim: int = REF_STATE_DIM, base_floor: float = 0.01) -> float:
    """Scale entropy floor inversely with state_dim."""
    return base_floor / max(1.0, state_dim / ref_dim)


def gprime_stress_bounds(cycle: Any, *, b_time: float = 0.080) -> ResourceBounds:
    """Stress/benchmark G' RBTA bounds aligned with ``estimate_mlp_memory_bytes``."""
    g = cycle.gprime
    g_mem = max(
        500_000,
        estimate_mlp_memory_bytes(
            cycle.state_dim, g.action_dim, g.hidden_dim, g.replay_capacity,
        ),
    )
    scaled_b_time = estimate_mlp_gprime_time_bound(cycle.state_dim, b_time)
    # Entropy floor scales inversely with state_dim: MLP converges faster on
    # larger grids (more diverse batch data → lower MC-dropout mutual info).
    scaled_floor = grid_floor(cycle.state_dim)
    return ResourceBounds(B_time=scaled_b_time, B_mem=g_mem, B_energy=50.0,
                          entropy_floor=scaled_floor)


def grid_scale(state_dim: int, ref_dim: int = REF_STATE_DIM) -> float:
    """Linear scale factor vs canonical 5×5 GridWorld state dimension."""
    return max(1.0, state_dim / ref_dim)


def estimate_gaussian_gprime_memory_bytes(state_dim: int) -> int:
    """Match Gaussian G' memory estimate in ``CognitiveCycle._collect_runtime_log``."""
    return max(10_000, state_dim * state_dim * 4 * 5)


def _is_mlp_gprime(gprime: Any) -> bool:
    return hasattr(gprime, "replay_capacity") and hasattr(gprime, "hidden_dim")


def estimated_grid_memory_bytes(state_dim: int, *, gprime: Any = None) -> Dict[str, int]:
    """Mirror ``CognitiveCycle._collect_runtime_log`` memory estimates per module."""
    if gprime is not None and _is_mlp_gprime(gprime):
        g_mem = estimate_mlp_memory_bytes(
            state_dim, gprime.action_dim, gprime.hidden_dim, gprime.replay_capacity,
        )
    else:
        g_mem = estimate_gaussian_gprime_memory_bytes(state_dim)
    return {
        "ASI": max(1_000, state_dim * 4 * 2),
        "WM": max(1_000, state_dim * 4 * 7),
        "G'": g_mem,
        "PE": max(1_000, state_dim * 4 * 3),
        "PEU": max(500, state_dim * 4),
    }


def scaled_time_bound(
    state_dim: int,
    base_time: float,
    *,
    headroom: float = 2.0,
    ref_dim: int = REF_STATE_DIM,
) -> float:
    """Scale a module time bound with state_dim and optional headroom."""
    return estimate_mlp_gprime_time_bound(state_dim, base_time, ref_dim=ref_dim) * headroom


def grid_rbta_bounds(
    cycle: Any = None,
    *,
    state_dim: Optional[int] = None,
    gprime: Any = None,
    b_time: float = 0.080,
    action_b_time: Optional[float] = None,
) -> Dict[str, ResourceBounds]:
    """Scale RBTA bounds with state_dim for large GridWorld runs."""
    sd = state_dim if state_dim is not None else cycle.state_dim
    gp = gprime if gprime is not None else cycle.gprime
    scale = grid_scale(sd)
    bounds: Dict[str, ResourceBounds] = {}
    mem_est = estimated_grid_memory_bytes(sd, gprime=gp) if scale > 1.0 else {}

    g_floor = grid_floor(sd)
    if _is_mlp_gprime(gp):
        g_mem = mem_est.get("G'", estimate_mlp_memory_bytes(
            sd, gp.action_dim, gp.hidden_dim, gp.replay_capacity,
        ))
        g_time = estimate_mlp_gprime_time_bound(sd, b_time)
        bounds["G'"] = ResourceBounds(B_time=g_time, B_mem=g_mem, B_energy=50.0,
                                      entropy_floor=g_floor)
    elif scale > 1.0:
        g_mem = mem_est["G'"]
        g_base = max(b_time, DEFAULT_MODULE_BOUNDS["G'"].B_time)
        g_time = scaled_time_bound(sd, g_base)
        bounds["G'"] = ResourceBounds(B_time=g_time, B_mem=g_mem, B_energy=50.0,
                                      entropy_floor=g_floor)

    if scale > 1.0:
        asi = DEFAULT_MODULE_BOUNDS["ASI"]
        action = DEFAULT_MODULE_BOUNDS["ACTION"]
        base_action_time = action_b_time if action_b_time is not None else action.B_time
        bounds["ASI"] = ResourceBounds(
            B_time=scaled_time_bound(sd, asi.B_time, headroom=1.5),
            B_mem=max(asi.B_mem, mem_est["ASI"]),
            B_energy=asi.B_energy * scale,
            entropy_floor=asi.entropy_floor,
        )
        bounds["ACTION"] = ResourceBounds(
            B_time=scaled_time_bound(sd, base_action_time, headroom=20.0),
            B_mem=action.B_mem,
            B_energy=action.B_energy * scale,
            entropy_floor=action.entropy_floor,
        )
        for mod in ("WM", "PE", "PEU"):
            default = DEFAULT_MODULE_BOUNDS[mod]
            bounds[mod] = ResourceBounds(
                B_time=scaled_time_bound(sd, default.B_time),
                B_mem=max(default.B_mem, mem_est[mod]),
                B_energy=default.B_energy,
                entropy_floor=default.entropy_floor,
            )
        for mod in ("MDIM",):
            default = DEFAULT_MODULE_BOUNDS[mod]
            bounds[mod] = ResourceBounds(
                B_time=scaled_time_bound(sd, default.B_time),
                B_mem=default.B_mem,
                B_energy=default.B_energy * scale,
                entropy_floor=default.entropy_floor,
            )
        for mod in ("CR", "HPM"):
            default = DEFAULT_MODULE_BOUNDS[mod]
            bounds[mod] = ResourceBounds(
                B_time=scaled_time_bound(sd, default.B_time),
                B_mem=default.B_mem,
                B_energy=default.B_energy * scale,
                entropy_floor=default.entropy_floor,
            )
    return bounds


def apply_grid_rbta_bounds(
    cycle: Any,
    *,
    b_time: float = 0.080,
    action_b_time: Optional[float] = None,
) -> bool:
    """Apply grid-scaled RBTA bounds. Returns True if any bound was updated."""
    updates = grid_rbta_bounds(
        cycle=cycle, b_time=b_time, action_b_time=action_b_time,
    )
    for module_id, bounds in updates.items():
        cycle.rbta.update_bounds(module_id, bounds)
    return bool(updates)


class WorldModelMLP:
    """NumPy MLP world model used by the cognitive cycle.

    Attributes:
        state_dim: Dimensionality of state vectors.
        action_dim: Dimensionality of action vectors.
        hidden_dim: Number of hidden units per layer.
    """

    # Empowerment estimation (D-077): MC-Dropout passes per action and a
    # hard cap on total forward passes per call, honouring A1.  With
    # action_dim=5 and K=8 this is 40 passes (~1.2M FLOPs) << 60M cap.
    EMPOWERMENT_MC_SAMPLES: int = 4
    EMPOWERMENT_FLOP_CAP: int = 32

    def __init__(
        self,
        state_dim: int = 84,
        action_dim: int = 5,
        hidden_dim: int = 128,
        seed: int = 42,
        lr: float = 0.2,
        replay_capacity: int = 2000,
        batch_size: int = 64,
        train_steps: int = 8,
        dropout_rate: float = 0.1,
        mc_samples: int = 10,
        position_dim: Optional[int] = None,
    ):
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.hidden_dim = hidden_dim
        self.lr = lr
        self.replay_capacity = replay_capacity
        self.batch_size = batch_size
        self.train_steps = train_steps
        self.dropout_rate = dropout_rate
        self.mc_samples = mc_samples
        self.position_dim = int(position_dim) if position_dim is not None else min(25, state_dim)
        self.rng = np.random.RandomState(seed)
        self._mc_rng = np.random.RandomState((seed + 1) % (2**32))

        input_dim = state_dim + action_dim

        # He initialization
        self.w1 = self.rng.normal(0, np.sqrt(2.0 / input_dim), (input_dim, hidden_dim)).astype(np.float32)
        self.b1 = np.zeros(hidden_dim, dtype=np.float32)
        self.w2 = self.rng.normal(0, np.sqrt(2.0 / hidden_dim), (hidden_dim, hidden_dim)).astype(np.float32)
        self.b2 = np.zeros(hidden_dim, dtype=np.float32)
        self.w3 = self.rng.normal(0, np.sqrt(2.0 / hidden_dim), (hidden_dim, state_dim)).astype(np.float32)
        self.b3 = np.zeros(state_dim, dtype=np.float32)

        # Cache for backward pass (set by predict, consumed by compute_gradient)
        self._last_input: Optional[np.ndarray] = None
        self._last_activations: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]] = None

        # Observability v4: cache last MC per-dim std + mutual_info.
        self._last_mc_per_dim_std: Optional[np.ndarray] = None
        self._last_mutual_info: float = 0.0  # p95-based (used for epistemic conf)
        self._last_mutual_info_mean: float = 0.0  # mean-based (diagnostics)
        # Input gradient cache for Φ (causal sensitivity) — set by _backward()
        self._last_input_grad: Optional[np.ndarray] = None
        # Output sensitivity cache: gradient of mean(out) w.r.t input — set by _backward()
        self._last_output_sens: Optional[np.ndarray] = None

        # Per-dimension attention weights (set by cycle.py each step)
        # Modulate gradient so high-attention dimensions drive more learning
        self._attention_weights: np.ndarray = np.ones(state_dim, dtype=np.float32)

        # Experience replay buffer
        self._replay_buffer: List[Tuple[np.ndarray, np.ndarray]] = []
        self._replay_idx: int = 0
        self.last_loss_components: Dict[str, float] = {
            "weighted_mse": 0.0,
            "position_ce": 0.0,
            "grad_norm": 0.0,
        }

        # SGD momentum (default 0.9)
        self._momentum: float = 0.9
        self._v: Dict[str, np.ndarray] = {
            "gprime_w1": np.zeros_like(self.w1),
            "gprime_b1": np.zeros_like(self.b1),
            "gprime_w2": np.zeros_like(self.w2),
            "gprime_b2": np.zeros_like(self.b2),
            "gprime_w3": np.zeros_like(self.w3),
            "gprime_b3": np.zeros_like(self.b3),
        }

    # ── Public Interface (G'-compatible) ──────────────────────

    @_checked_math()
    def predict(
        self, state: StateVector, action: np.ndarray
    ) -> Tuple[StateVector, float]:
        """Predict next state given current state and action via MC Dropout.

        Runs *mc_samples* stochastic forward passes with dropout mask on
        hidden layers.  Returns the mean prediction and a confidence
        derived from prediction variance across the ensemble.

        Args:
            state: Current state vector (state_dim,).
            action: Action vector (action_dim,), typically one-hot.

        Returns:
            Tuple of (predicted_state, confidence):
                predicted_state: Mean prediction across MC samples.
                confidence: Prediction confidence in [0, 1], scaled by
                    epistemic uncertainty — lower when MC variance is high.
        """
        x = self._validated_input(state, action)

        # MC Dropout forward passes
        mc_outs: List[np.ndarray] = []
        for _ in range(self.mc_samples):
            z1, z2, out = self._forward_mc(x)
            _check_forward(z1, z2, out)
            mc_outs.append(out)

        # Confidence (G-002 / D-080): purely epistemic via MC-Dropout variance.
        #   epistemic  = MC-Dropout variance across the *mc_samples*
        #                stochastic forward passes; high when the model is
        #                uncertain about its own parameters (e.g. on
        #                out-of-distribution inputs), low on well-learned
        #                regions. Approximated as mutual_info = log(1+var).
        #   Note: aleatoric confidence via exp(-MSE) is NOT used here because
        #         the true next state is unavailable at prediction time —
        #         comparing against the current state would reward predicting
        #         "no change" and penalize correct movement predictions.
        # Per-dim MC variance. Mean over dims dilutes sparse high-uncertainty
        # axes on large GridWorld states (sd≈309); use p95 for epistemic conf.
        samples = np.stack(mc_outs)
        try:
            mean_out = samples.mean(axis=0)
            per_dim_var = samples.var(axis=0)
            var_mean = float(per_dim_var.mean())
        except FloatingPointError:
            mean_out = samples.mean(axis=0, dtype=np.float64).astype(np.float32)
            per_dim_var = samples.var(axis=0, dtype=np.float64)
            var_mean = float(per_dim_var.mean())
        _check_forward(mean_out, per_dim_var)
        var_p95 = float(np.percentile(per_dim_var, 95)) if per_dim_var.size else var_mean
        # mutual information ≈ log(1 + var) clipped to [0, ~1.1]
        mutual_info = float(np.log1p(min(var_p95, 2.0)))
        mutual_info_mean = float(np.log1p(min(var_mean, 2.0)))
        std = np.sqrt(per_dim_var).astype(np.float32)
        # confidence = 1.0 - 0.5 * mutual_info  (pure epistemic, p95-based)
        confidence = float(np.clip(1.0 - 0.5 * mutual_info, 0.01, 1.0))
        if not np.isfinite([confidence, mutual_info_mean, mutual_info]).all() or not np.isfinite(std).all():
            raise ValueError("world-model confidence is non-finite")

        self._last_input = x
        self._last_activations = (mean_out,)
        self._last_mc_per_dim_std = std
        self._last_mutual_info = mutual_info
        self._last_mutual_info_mean = mutual_info_mean

        return (
            StateVector(
                values=mean_out.astype(np.float32),
                precision=np.full(self.state_dim, confidence, dtype=np.float32),
                timestamp=state.timestamp + 1.0,
                grounding_level=state.grounding_level,
            ),
            confidence,
        )

    @_checked_math()
    def learn(
        self,
        state_t: StateVector,
        action: np.ndarray,
        state_t1: StateVector,
        error: float,
    ) -> None:
        """Learn from observed transitions using SGD and bounded replay.

        The reference cycle uses uniform per-dimension learning weights.

        Hybrid schedule (G-017 / D-080):
          - Warm-up (`len(replay_buffer) < batch_size`): a single ONLINE
            gradient step on the just-observed transition. Mini-batch
            training is impossible with fewer than `batch_size` samples,
            so the buffer is filled with one-pass online updates.
          - Steady state (`len(replay_buffer) >= batch_size`): REPLAY-ONLY
            training on `train_steps` mini-batches sampled from the
            buffer. The current transition is in the buffer and is
            learned only if sampled — there is NO concurrent online
            step, so transitions are never learned twice in one cycle
            (the early `return` in the warm-up branch guarantees this).

        Both branches use the SAME learning rate (`lr * 0.5`) so the
        warm-up and steady-state update magnitudes cannot conflict.
        A failed mini-batch rolls back the entire call. Gradient application
        replaces arrays, so retaining their previous references is sufficient.

        Args:
            state_t: State at time t.
            action: Action taken.
            state_t1: Observed state at time t+1 (target).
            error: Scalar prediction error (logged, not used in gradient — per-dim attention weights modulate instead).
        """
        x = self._validated_input(state_t, action)
        target = self._validated_target(state_t1)
        if not np.isfinite(float(error)):
            raise ValueError("learning error must be finite")

        # Redo forward pass with the actual action for immediate learning
        z1, z2, out = self._forward(x)
        _check_forward(z1, z2, out)

        parameters = self.w1, self.b1, self.w2, self.b2, self.w3, self.b3
        velocities = self._v.copy()
        diagnostics = self._last_input_grad, self._last_output_sens, self.last_loss_components
        rng_state = None

        # Store in replay buffer
        replay_len_before = len(self._replay_buffer)
        replay_idx_before = self._replay_idx
        replaced = None
        if len(self._replay_buffer) < self.replay_capacity:
            self._replay_buffer.append((x.copy(), target.copy()))
        else:
            slot = self._replay_idx % self.replay_capacity
            replaced = self._replay_buffer[slot]
            self._replay_buffer[slot] = (x.copy(), target.copy())
        self._replay_idx += 1

        try:
            # Unified learning rate for both branches (G-017 fix).
            effective_lr = self.lr * 0.5

            # Warm-up: buffer too small to form a mini-batch — single online
            # step, then return (no replay in the same cycle).
            if len(self._replay_buffer) < self.batch_size:
                grad = self._backward(x, z1, z2, out, target, per_dim_weights=self._attention_weights)
                self._apply_gradient(grad, lr=effective_lr)
                self._last_input = x
                self._last_activations = (z1, z2, out)
                return

            # Steady state: replay-only. The current transition is in the
            # buffer and is learned only if sampled into a mini-batch.
            batch_size = self.batch_size
            n_steps = self.train_steps
            rng_state = self.rng.get_state()
            for _ in range(n_steps):
                indices = self.rng.randint(0, len(self._replay_buffer), size=batch_size)
                X = np.stack([self._replay_buffer[i][0] for i in indices]).astype(np.float32)
                T = np.stack([self._replay_buffer[i][1] for i in indices]).astype(np.float32)
                if not np.all(np.isfinite(X)) or not np.all(np.isfinite(T)):
                    raise ValueError("replay batch contains non-finite values")
                Z1, Z2, Out = self._forward_batch(X)
                _check_forward(Z1, Z2, Out)
                avg_grad = self._backward_batch(X, Z1, Z2, Out, T, per_dim_weights=self._attention_weights)
                self._apply_gradient(avg_grad, lr=effective_lr)
            self._last_input = x
            self._last_activations = (z1, z2, out)
        except Exception:
            self.w1, self.b1, self.w2, self.b2, self.w3, self.b3 = parameters
            self._v.update(velocities)
            self._last_input_grad, self._last_output_sens, self.last_loss_components = diagnostics
            if rng_state is not None:
                self.rng.set_state(rng_state)
            self._replay_idx = replay_idx_before
            if replay_len_before < self.replay_capacity:
                del self._replay_buffer[replay_len_before:]
            elif replaced is not None:
                self._replay_buffer[replay_idx_before % self.replay_capacity] = replaced
            raise

    def _validated_input(self, state: StateVector, action: np.ndarray) -> np.ndarray:
        values = np.asarray(state.values)
        precision = np.asarray(state.precision)
        if values.shape != (self.state_dim,) or precision.shape != (self.state_dim,):
            raise ValueError("world-model state has an unexpected shape")
        try:
            if not np.all(np.isfinite(values)) or not np.all(np.isfinite(precision)):
                raise ValueError("world-model state contains non-finite values")
            with np.errstate(over="ignore", invalid="ignore"):
                state_values = np.asarray(values, dtype=np.float32)
                action_values = np.asarray(action, dtype=np.float32)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("world-model input is not a finite numeric array") from exc
        if action_values.shape != (self.action_dim,):
            raise ValueError("world-model action has an unexpected shape")
        if not np.all(np.isfinite(state_values)) or not np.all(np.isfinite(action_values)):
            raise ValueError("world-model input contains non-finite values")
        return np.concatenate([state_values, action_values]).astype(np.float32, copy=False)

    def _validated_target(self, state: StateVector) -> np.ndarray:
        target = np.asarray(state.values)
        if target.shape != (self.state_dim,):
            raise ValueError("world-model target has an unexpected shape")
        try:
            target = np.asarray(target, dtype=np.float32)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("world-model target is not numeric") from exc
        if not np.all(np.isfinite(target)):
            raise ValueError("world-model target contains non-finite values")
        return target.copy()

    def last_input_sensitivity(self, state_dim: int) -> float:
        """Return Φ = ||d_mean(out)/dx_state|| / sqrt(state_dim).

        Unlike the loss gradient (which vanishes when prediction error → 0),
        this measures how the model's PREDICTION changes with respect to its
        input — the causal sensitivity of the learned world model.  High Φ
        means small input changes cause large prediction changes (critical
        regime).  Low Φ means the model is insensitive (converged / saturated).

        The gradient of mean(out) w.r.t input is computed during ``_backward()``
        with minimal extra cost (~one additional backprop pass per layer).

        Args:
            state_dim: Dimensionality of the state portion of the input.

        Returns:
            Raw input sensitivity in [0.0, INPUT_SENSITIVITY_MAX]. Falls back
            to ``DEFAULT_INPUT_SENSITIVITY`` if no backward pass has run yet.
        """
        from phca.config import DEFAULT_INPUT_SENSITIVITY, INPUT_SENSITIVITY_MAX
        sens = self._last_output_sens if self._last_output_sens is not None else self._last_input_grad
        if sens is None:
            return DEFAULT_INPUT_SENSITIVITY
        grad_state = sens[:state_dim]
        phi = float(np.linalg.norm(grad_state)) / np.sqrt(float(state_dim))
        return float(np.clip(phi, 0.0, INPUT_SENSITIVITY_MAX))

    def reset(self) -> None:
        """Reset forward/backward cache. Weights and replay buffer persist across episodes."""
        self._last_input = None
        self._last_activations = None

    # ── Internal Methods ──────────────────────────────────────

    def _forward(self, x: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Forward pass.

        Args:
            x: Input vector (state_dim + action_dim,).

        Returns:
            Tuple of (z1, z2, out):
                z1: Pre-activation of layer 1.
                z2: Pre-activation of layer 2.
                out: Sigmoid output (state_dim,).
        """
        z1 = x @ self.w1 + self.b1
        a1 = np.maximum(0, z1)
        z2 = a1 @ self.w2 + self.b2
        a2 = np.maximum(0, z2)
        z3 = a2 @ self.w3 + self.b3
        out = z3  # linear output — GridWorld states contain values 0, 1, 2
        return z1, z2, out

    def _forward_batch(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Batched forward pass over a mini-batch (Phase 5 / D-092)."""
        Z1 = X @ self.w1 + self.b1
        A1 = np.maximum(0, Z1)
        Z2 = A1 @ self.w2 + self.b2
        A2 = np.maximum(0, Z2)
        Out = A2 @ self.w3 + self.b3  # linear output
        return Z1, Z2, Out

    def _backward_batch(
        self, X: np.ndarray, Z1: np.ndarray, Z2: np.ndarray,
        Out: np.ndarray, T: np.ndarray,
        per_dim_weights: Optional[np.ndarray] = None,
    ) -> Dict[str, np.ndarray]:
        """Batched backward pass of attention-weighted MSE loss.

        Mirrors _backward (attention-weighted MSE + conditional softmax CE
        on the first min(25, S) agent-position dims, gradient clipping to
        [-1,1]) then averages over the batch.

        Args:
            per_dim_weights: Attention weights (S,). If None, uniform.
        """
        B, S = Out.shape
        n = float(S)
        d_out = (Out - T) / n  # (B, S)
        if per_dim_weights is not None:
            d_out = d_out * per_dim_weights[np.newaxis, :]  # (B, S) * (1, S)

        # Conditional CE on the agent-position dims. For GridWorld this is
        # size^2; default remains min(25, S) for backward compatibility.
        pos_dim = min(max(int(self.position_dim), 0), S)
        if pos_dim >= 2:
            pos_target = T[:, :pos_dim]
            mask = pos_target.max(axis=1) > 0.5
            if mask.any():
                logits = Out[:, :pos_dim].astype(np.float32, copy=True)
                logits -= logits.max(axis=1, keepdims=True)
                exp_l = np.exp(logits)
                probs = exp_l / (exp_l.sum(axis=1, keepdims=True) + 1e-8)
                ce_grad = probs.copy()
                pos_idx = np.argmax(pos_target, axis=1)
                rows = np.where(mask)[0]
                ce_grad[rows, pos_idx[rows]] -= 1.0
                d_out[:, :pos_dim] += np.where(mask[:, None], ce_grad, 0.0) / n

        A1 = np.maximum(0, Z1)
        A2 = np.maximum(0, Z2)

        d_z3 = d_out
        grad_w3 = A2.T @ d_z3          # (H, S)
        grad_b3 = d_z3.sum(axis=0)     # (S,)
        d_a2 = d_z3 @ self.w3.T        # (B, H)
        d_z2 = d_a2 * (Z2 > 0).astype(np.float32)
        grad_w2 = A1.T @ d_z2          # (H, H)
        grad_b2 = d_z2.sum(axis=0)     # (H,)
        d_a1 = d_z2 @ self.w2.T        # (B, H)
        d_z1 = d_a1 * (Z1 > 0).astype(np.float32)
        grad_w1 = X.T @ d_z1           # (in, H)
        grad_b1 = d_z1.sum(axis=0)     # (H,)

        inv = 1.0 / float(B)
        grads = (grad_w1 * inv, grad_b1 * inv, grad_w2 * inv, grad_b2 * inv,
                 grad_w3 * inv, grad_b3 * inv)
        _clip_gradients(grads)
        grad_w1, grad_b1, grad_w2, grad_b2, grad_w3, grad_b3 = grads

        grad_norm = float(np.sqrt(sum(float(np.sum(g * g)) for g in grads)))
        self.last_loss_components = {
            "weighted_mse": _half_mse(Out, T),
            "position_ce": self._position_cross_entropy(Out, T),
            "grad_norm": grad_norm,
        }

        return {
            "gprime_w1": np.ascontiguousarray(grad_w1.astype(np.float32)),
            "gprime_b1": np.ascontiguousarray(grad_b1.astype(np.float32)),
            "gprime_w2": np.ascontiguousarray(grad_w2.astype(np.float32)),
            "gprime_b2": np.ascontiguousarray(grad_b2.astype(np.float32)),
            "gprime_w3": np.ascontiguousarray(grad_w3.astype(np.float32)),
            "gprime_b3": np.ascontiguousarray(grad_b3.astype(np.float32)),
        }

    def _forward_mc(self, x: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Stochastic forward pass with dropout (inference only).

        Applies dropout mask to both hidden layers.  Each call uses a
        fresh mask sampled from a separate RNG so training determinism
        is unaffected.
        """
        z1 = x @ self.w1 + self.b1
        a1 = np.maximum(0, z1)
        mask1 = self._mc_rng.binomial(1, 1.0 - self.dropout_rate, size=a1.shape).astype(np.float32)
        a1 *= mask1 / (1.0 - self.dropout_rate)

        z2 = a1 @ self.w2 + self.b2
        a2 = np.maximum(0, z2)
        mask2 = self._mc_rng.binomial(1, 1.0 - self.dropout_rate, size=a2.shape).astype(np.float32)
        a2 *= mask2 / (1.0 - self.dropout_rate)

        out = a2 @ self.w3 + self.b3
        return z1, z2, out

    def _backward(
        self,
        x: np.ndarray,
        z1: np.ndarray,
        z2: np.ndarray,
        out: np.ndarray,
        target: np.ndarray,
        per_dim_weights: Optional[np.ndarray] = None,
    ) -> Dict[str, np.ndarray]:
        """Backward pass of attention-weighted MSE loss.

        Computes gradients of MSE = 0.5 * mean(w * (out - target)²) w.r.t.
        all parameters, where w are per-dimension attention weights.
        High-attention dimensions produce larger gradients.

        Args:
            x: Input vector (state_dim + action_dim,).
            z1: Pre-activation of layer 1 (hidden_dim,).
            z2: Pre-activation of layer 2 (hidden_dim,).
            out: Linear output (state_dim,).
            target: Target vector (state_dim,).
            per_dim_weights: Attention weights (state_dim,). If None, uniform.

        Returns:
            Dict mapping parameter keys to gradient arrays.
        """
        # dL/d(out) for attention-weighted MSE: w * (out - target) / state_dim
        n = float(out.shape[0])
        d_out = (out - target) / n
        if per_dim_weights is not None:
            d_out = d_out * per_dim_weights

        # Add cross-entropy on agent position dims. Treats out[:position_dim]
        # as logits for a softmax over the agent-position map.
        # This gives a strong gradient signal for learning position dynamics.
        pos_dim = min(max(int(self.position_dim), 0), out.shape[0])
        pos_target = target[:pos_dim] if pos_dim > 0 else np.array([], dtype=np.float32)
        pos_idx = int(np.argmax(pos_target)) if pos_dim > 0 else 0
        if pos_dim >= 2 and pos_target.max() > 0.5:  # valid one-hot position in target
            logits = out[:pos_dim].copy()
            logits -= logits.max()  # numerical stability
            exp_l = np.exp(logits)
            probs = exp_l / (exp_l.sum() + 1e-8)
            ce_grad = probs.copy()
            ce_grad[pos_idx] -= 1.0  # = softmax - one_hot
            d_out[:pos_dim] += ce_grad / n  # same scaling as MSE

        a1 = np.maximum(0, z1)
        a2 = np.maximum(0, z2)

        # Layer 3: Linear(128 -> 84)
        d_z3 = d_out
        grad_w3 = np.outer(a2, d_z3)
        grad_b3 = d_z3

        # Layer 2: ReLU + Linear(128 -> 128)
        d_a2 = d_z3 @ self.w3.T
        d_z2 = d_a2 * (z2 > 0).astype(np.float32)
        grad_w2 = np.outer(a1, d_z2)
        grad_b2 = d_z2

        # Layer 1: ReLU + Linear(89 -> 128)
        d_a1 = d_z2 @ self.w2.T
        d_z1 = d_a1 * (z1 > 0).astype(np.float32)
        grad_w1 = np.outer(x, d_z1)
        grad_b1 = d_z1

        # Cache input gradient for Φ (causal sensitivity) — zero extra compute
        self._last_input_grad = (d_z1 @ self.w1.T).astype(np.float32)

        # Cache output sensitivity: gradient of mean(out) w.r.t input.
        # Unlike dL/dx (which vanishes when prediction error → 0), this
        # captures how the prediction itself changes with input, which is
        # meaningful even for a perfectly trained model.
        d_out_sens = np.full_like(self.b3, 1.0 / self.state_dim)
        d_a2_sens = d_out_sens @ self.w3.T
        d_z2_sens = d_a2_sens * (z2 > 0).astype(np.float32)
        d_a1_sens = d_z2_sens @ self.w2.T
        d_z1_sens = d_a1_sens * (z1 > 0).astype(np.float32)
        self._last_output_sens: np.ndarray = (d_z1_sens @ self.w1.T).astype(np.float32)

        # Gradient clipping
        _check_forward(self._last_input_grad, self._last_output_sens)
        _clip_gradients((grad_w1, grad_b1, grad_w2, grad_b2, grad_w3, grad_b3))

        grad_norm = float(np.sqrt(sum(
            float(np.sum(g * g))
            for g in (grad_w1, grad_b1, grad_w2, grad_b2, grad_w3, grad_b3)
        )))
        self.last_loss_components = {
            "weighted_mse": _half_mse(out, target),
            "position_ce": self._position_cross_entropy(out, target),
            "grad_norm": grad_norm,
        }

        return {
            "gprime_w1": np.ascontiguousarray(grad_w1.astype(np.float32)),
            "gprime_b1": np.ascontiguousarray(grad_b1.astype(np.float32)),
            "gprime_w2": np.ascontiguousarray(grad_w2.astype(np.float32)),
            "gprime_b2": np.ascontiguousarray(grad_b2.astype(np.float32)),
            "gprime_w3": np.ascontiguousarray(grad_w3.astype(np.float32)),
            "gprime_b3": np.ascontiguousarray(grad_b3.astype(np.float32)),
        }

    @staticmethod
    def _compute_confidence(prediction: np.ndarray, target: np.ndarray) -> float:
        """Compute prediction confidence from MSE loss.

        confidence = exp(-mean_MSE)
        where MSE = 0.5 * mean((prediction - target)²)
        - perfect prediction (MSE ≈ 0) → 1.0
        - For GridWorld states {0, 1, 2}, random pred ≈1 gives MSE ≈0.5 → ~0.6
        - poor prediction (MSE > 2) → ~0.14

        Args:
            prediction: Linear output (state_dim,).
            target: Target vector (state_dim,).

        Returns:
            Confidence in [0, 1].
        """
        mse = _half_mse(prediction, target)
        return float(np.exp(-max(mse, 0.0)))

    def _position_cross_entropy(self, prediction: np.ndarray, target: np.ndarray) -> float:
        """Diagnostic CE over the configured agent-position dimensions."""
        prediction = np.asarray(prediction)
        target = np.asarray(target)
        if prediction.ndim == 2 and target.ndim == 2:
            pos_dim = min(max(int(self.position_dim), 0), prediction.shape[1], target.shape[1])
            if pos_dim < 2:
                return 0.0
            pos_target = target[:, :pos_dim]
            mask = pos_target.max(axis=1) > 0.5
            if not bool(mask.any()):
                return 0.0
            logits = prediction[:, :pos_dim].astype(np.float64, copy=True)
            logits -= logits.max(axis=1, keepdims=True)
            exp_l = np.exp(logits)
            probs = exp_l / (exp_l.sum(axis=1, keepdims=True) + 1e-8)
            pos_idx = np.argmax(pos_target, axis=1)
            rows = np.where(mask)[0]
            selected = probs[rows, pos_idx[rows]]
            return float(np.mean(-np.log(np.maximum(selected, 1e-8))))

        prediction = prediction.reshape(-1)
        target = target.reshape(-1)
        pos_dim = min(max(int(self.position_dim), 0), prediction.shape[0], target.shape[0])
        if pos_dim < 2:
            return 0.0
        pos_target = target[:pos_dim]
        if float(np.max(pos_target)) <= 0.5:
            return 0.0
        logits = prediction[:pos_dim].astype(np.float64, copy=True)
        logits -= float(np.max(logits))
        exp_l = np.exp(logits)
        probs = exp_l / (float(np.sum(exp_l)) + 1e-8)
        pos_idx = int(np.argmax(pos_target))
        return float(-np.log(max(float(probs[pos_idx]), 1e-8)))

    def _apply_gradient(
        self, grad: Dict[str, np.ndarray], lr: float = 0.01
    ) -> None:
        """Apply gradient via SGD with momentum (default 0.9).

        Args:
            grad: Dict with keys matching get_theta().
            lr: Learning rate.
        """
        parameter_names = ("w1", "b1", "w2", "b2", "w3", "b3")
        velocity_names = (
            "gprime_w1", "gprime_b1", "gprime_w2",
            "gprime_b2", "gprime_w3", "gprime_b3",
        )
        candidate_velocities: Dict[str, np.ndarray] = {}
        candidate_parameters: Dict[str, np.ndarray] = {}
        for parameter_name, velocity_name in zip(parameter_names, velocity_names):
            gradient = np.asarray(grad[velocity_name], dtype=np.float32)
            if gradient.shape != getattr(self, parameter_name).shape or not np.all(np.isfinite(gradient)):
                raise ValueError("gradient contains non-finite or mismatched values")
            velocity = (self._momentum * self._v[velocity_name] + lr * gradient).astype(
                np.float32, copy=False,
            )
            parameter = (getattr(self, parameter_name) - velocity).astype(np.float32, copy=False)
            if not np.all(np.isfinite(velocity)) or not np.all(np.isfinite(parameter)):
                raise ValueError("gradient update would make model state non-finite")
            candidate_velocities[velocity_name] = velocity
            candidate_parameters[parameter_name] = parameter

        for parameter_name, velocity_name in zip(parameter_names, velocity_names):
            setattr(self, parameter_name, candidate_parameters[parameter_name])
            self._v[velocity_name] = candidate_velocities[velocity_name]

    def get_prediction_accuracy(self, state, action, target) -> float:
        """Get MLP prediction accuracy (G-019 compatibility).
        Uses MSE-based confidence: exp(-0.5 * mean((pred - target)^2)).
        """
        x = np.concatenate([state.astype(np.float32), action.astype(np.float32)])
        _, _, out = self._forward(x)
        return self._compute_confidence(out, target.astype(np.float32))

    def estimate_empowerment(self, state) -> float:
        """Estimate empowerment I(S'; A | S) via MC-Dropout (D-077).

        Replaces the previous constant stub (which returned 0.3 / 0.2
        regardless of state — see docs/phase4_gap_closure_report.md
        overclaim correction). Uses the existing MC-Dropout forward path
        (`_forward_mc`) to estimate, for the given state, how much the
        predicted-next-state distribution differs across actions
        (between-action variance) relative to the per-action epistemic
        uncertainty (within-action variance).

        Mutual-information approximation (Gaussian differential-entropy
        form):

            MI ≈ 0.5 * log(1 + V_between / (V_within + ε))

        where  V_between = Var over actions of the per-action mean
                prediction (how distinct outcomes are per action), and
                V_within  = mean over actions of the MC variance for
                that action (model uncertainty). High MI ⟺ different
                actions produce reliably different outcomes.

        A1 (Resource Boundedness): the count of forward passes is capped
        at `EMPOWERMENT_FLOP_CAP` (= 32). For action_dim=5 with K=8
        samples this is 40 passes ≈ 1.2M FLOPs — well under
        `ENERGY_NORM_FLOPS` (60M). When the cap would be exceeded, K is
        reduced rather than action coverage, so all actions remain
        represented.

        Args:
            state: A `StateVector` or 1-D ndarray of shape (state_dim,).
                May be None for callers that mirror the Gaussian G'
                signature.

        Returns:
            Empowerment in [0.0, 1.0]. Falls back to 0.3 only when the
            state is None/invalid or the computation diverges.
        """
        if state is None:
            return 0.3
        values = getattr(state, "values", state)
        try:
            s = np.asarray(values, dtype=np.float32)
            if s.shape[0] != self.state_dim or self.action_dim < 2:
                return 0.3
        except Exception:
            return 0.3

        K = self.EMPOWERMENT_MC_SAMPLES  # per-action MC passes
        # A1 FLOP cap: reduce K if action_dim * K exceeds the cap.
        if self.action_dim * K > self.EMPOWERMENT_FLOP_CAP:
            K = max(1, self.EMPOWERMENT_FLOP_CAP // self.action_dim)

        per_action_means: List[np.ndarray] = []
        per_action_vars: List[float] = []
        for a_idx in range(self.action_dim):
            action = np.zeros(self.action_dim, dtype=np.float32)
            action[a_idx] = 1.0
            x = np.concatenate([s, action])
            outs: List[np.ndarray] = []
            for _ in range(K):
                _, _, out = self._forward_mc(x)
                outs.append(out)
            outs_arr = np.stack(outs, axis=0)  # (K, state_dim)
            per_action_means.append(outs_arr.mean(axis=0))
            per_action_vars.append(float(outs_arr.var(axis=0).mean()))

        means_arr = np.stack(per_action_means, axis=0)  # (action_dim, state_dim)
        v_between = float(means_arr.var(axis=0).mean())  # spread across actions
        v_within = float(np.mean(per_action_vars)) if per_action_vars else 0.0
        if not np.isfinite(v_between) or not np.isfinite(v_within):
            return 0.3
        mi = 0.5 * float(np.log1p(v_between / (v_within + _EPS)))
        return float(np.clip(mi, 0.0, 1.0))

    def uncertainty_snapshot(self) -> Dict[str, Any]:
        """Observability v4: MC-Dropout uncertainty portrait (MLP G').

        Returns the cached per-dim MC std and mutual information from the last
        ``predict`` call (zero recomputation). ``kind`` is ``"mlp"``.
        """
        std = self._last_mc_per_dim_std
        return {
            "kind": "mlp",
            "per_dim_std": (std.copy() if std is not None else None),
            "mutual_info": float(self._last_mutual_info),
        }

    def __repr__(self) -> str:
        n_params = (
            (self.state_dim + self.action_dim) * self.hidden_dim
            + self.hidden_dim
            + self.hidden_dim ** 2
            + self.hidden_dim
            + self.hidden_dim * self.state_dim
            + self.state_dim
        )
        return (
            f"WorldModelMLP("
            f"state_dim={self.state_dim}, action_dim={self.action_dim}, "
            f"hidden_dim={self.hidden_dim}, lr={self.lr}, "
            f"params={n_params})"
        )
