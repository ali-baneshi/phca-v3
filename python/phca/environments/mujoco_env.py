"""
MuJoCo Simple Environment Wrapper — PHCA v3.0

Wraps a gymnasium MuJoCo environment (Cartpole, Pendulum, Reacher)
into the PHCA cognitive cycle's environment interface.

Discretises continuous action spaces into ≤5 discrete bins.
State vector is the raw observation array from the MuJoCo environment.

Cross-ref: docs/mujoco_integration_plan.md
"""

from __future__ import annotations

import threading
from typing import Dict, List, Optional, Tuple

import gymnasium as gym
import numpy as np

from phca.environments.protocol import validate_observation


class MuJoCoSimpleEnv:
    """Minimal MuJoCo environment wrapper for the PHCA cognitive cycle.

    Implements the EnvironmentProtocol interface (and extras needed by
    CognitiveCycle) so that MuJoCo physics environments can drive the
    cycle with no changes to the cycle orchestrator.

    Attributes:
        env_name: gymnasium environment ID (e.g. 'InvertedPendulum-v5').
        action_space_size: Number of discrete actions (≤5).
        size: Stub attribute for CognitiveCycle (set to 1, non-grid).
    """

    # ── Discretisation maps ──────────────────────────────────
    # Maps environment ID → {discrete_idx: continuous_action_vector}

    _ACTION_MAPS: Dict[str, Dict[int, np.ndarray]] = {
        "InvertedPendulum-v5": {
            0: np.array([-3.0], dtype=np.float32),   # push left
            1: np.array([0.0], dtype=np.float32),     # do nothing
            2: np.array([3.0], dtype=np.float32),     # push right
        },
        "Pendulum-v1": {
            0: np.array([-2.0], dtype=np.float32),    # torque left
            1: np.array([0.0], dtype=np.float32),     # no torque
            2: np.array([2.0], dtype=np.float32),     # torque right
        },
    }

    # Reacher uses 2D action space; discretise via grid of 5 points
    _REACHER_ACTIONS: Dict[int, np.ndarray] = {
        0: np.array([-1.0, -1.0], dtype=np.float32),
        1: np.array([-1.0,  1.0], dtype=np.float32),
        2: np.array([ 0.0,  0.0], dtype=np.float32),
        3: np.array([ 1.0, -1.0], dtype=np.float32),
        4: np.array([ 1.0,  1.0], dtype=np.float32),
    }

    # Phase 6 / A3 + Phase 7 / A1: envs with a true continuous action space.
    # Pendulum-v1 torque ∈ [-2, 2], dim 1. Reacher-v5 actuator ∈ [-1, 1]^2, dim 2.
    _CONTINUOUS_ENVS: Dict[str, Tuple[np.ndarray, np.ndarray, int]] = {
        "Pendulum-v1": (np.array([-2.0], dtype=np.float32),
                        np.array([2.0], dtype=np.float32), 1),
        "Reacher-v5": (np.array([-1.0, -1.0], dtype=np.float32),
                       np.array([1.0, 1.0], dtype=np.float32), 2),
    }

    # ── Action names (for PHCA logging and get_action_names) ─

    _ACTION_NAMES: Dict[str, List[str]] = {
        "InvertedPendulum-v5": ["PUSH_LEFT", "STAY", "PUSH_RIGHT"],
        "Pendulum-v1": ["TORQUE_LEFT", "STAY", "TORQUE_RIGHT"],
        "Reacher-v5": ["MOVE_SW", "MOVE_NW", "STAY", "MOVE_NE", "MOVE_SE"],
    }

    def __init__(
        self,
        env_name: str = "InvertedPendulum-v5",
        seed: int = 42,
        render_mode: Optional[str] = None,
    ):
        """Initialise the MuJoCo environment wrapper.

        Args:
            env_name: gymnasium MuJoCo environment ID.
            seed: Random seed for reproducibility.
            render_mode: Gymnasium render mode (None for headless,
                "human" for visualisation).
        """
        self.env_name = env_name
        self._env = gym.make(env_name, render_mode=render_mode)
        self._sim_lock = threading.RLock()
        self._rng = np.random.RandomState(seed)
        self._seed = seed

        # Build discrete-to-continuous action mapping
        self._action_map: Dict[int, np.ndarray] = self._build_action_map()
        # Phase 6 / A3: continuous envs expose a true continuous space;
        # action_space_size = continuous dim so the MLP learns continuous
        # dynamics. Discrete envs keep action_space_size = len(action_map).
        self._continuous_cfg = self._CONTINUOUS_ENVS.get(env_name)
        if self._continuous_cfg is not None:
            self.action_space_size: int = self._continuous_cfg[2]
        else:
            self.action_space_size = len(self._action_map)

        # Observation cache — _get_observation() returns this
        self._last_obs: Optional[np.ndarray] = None

        # State normalisation statistics (populated lazily in Phase 2+)
        self._obs_min: Optional[np.ndarray] = None
        self._obs_max: Optional[np.ndarray] = None

        # Index of the "do nothing" action for CognitiveCycle._select_action()
        # Determined from action names: find the one labelled "STAY"
        self.stay_action: int = self._find_stay_action()

        # Stub for CognitiveCycle compatibility.
        # CognitiveCycle.__init__ logs grid_size=env.size.
        # _compute_distance_gain() checks hasattr(env, 'grid') first,
        # so this stub is never used for distance calculations.
        self.size = 1  # non-grid environment

        # Forgetting-benchmark task state
        self._task_goal_reference: Optional[np.ndarray] = None
        self._task_goal_threshold: float = 0.90

        # Initial reset populates the observation cache
        self.reset(seed=seed)

    # ── Public interface (EnvironmentProtocol + extras) ──────

    def apply_task_layout(self, task_params: dict) -> None:
        """Configure environment for a specific forgetting-benchmark task.

        Pendulum tasks supply ``goal_reference`` (target obs vector) and
        optionally ``goal_threshold`` (cosine-similarity threshold for
        ``goal_reached``, default 0.90).  GridWorld tasks supply
        ``goal_pos``/``obstacles`` — stub accepts arbitrary keys for
        API compatibility; values not consumed.
        """
        ref = task_params.get("goal_reference")
        if ref is not None:
            self._task_goal_reference = np.asarray(ref, dtype=np.float32)
        else:
            self._task_goal_reference = None
        self._task_goal_threshold = task_params.get("goal_threshold", 0.90)

    def get_possible_actions(self) -> List[str]:
        """Return list of action names."""
        return list(self.get_action_names())

    def get_observation(self) -> np.ndarray:
        """Public observation accessor (EnvironmentProtocol).

        Returns the last valid observation. After a rejected step,
        ``observation_stale`` marks this cache as unsuitable for learning.
        Delegates to ``_get_observation()``.
        """
        return self._get_observation()

    def get_goal_position(self) -> Optional[Tuple[int, int]]:
        """Return None — MuJoCo environments don't have grid positions.

        The cognitive cycle's _compute_distance_gain() falls back to
        0.5 (neutral distance gain) when goal_position is None.
        """
        return None

    def get_action_names(self) -> List[str]:
        """Return human-readable action names for logging.

        Continuous envs expose τ-dimension labels (not discrete MOVE_* grid).
        """
        if self._continuous_cfg is not None:
            dim = int(self._continuous_cfg[2])
            if self.env_name == "Pendulum-v1":
                return ["τ"][:dim]
            if self.env_name == "Reacher-v5":
                return ["τ₀", "τ₁"][:dim]
            return [f"τ{i}" for i in range(dim)]
        return list(
            self._ACTION_NAMES.get(
                self.env_name,
                [f"ACT_{i}" for i in range(self.action_space_size)],
            )
        )

    def get_action_space(self):
        """Return this env's action space (Phase 6 / A1, A3).

        Pendulum-v1 → ContinuousSpace([-2,2], dim=1) (true continuous torque).
        Cartpole / Reacher → DiscreteSpace over the configured action map
        (Reacher-continuous is a Phase 7 target).
        """
        from phca.config import DiscreteSpace, ContinuousSpace
        if self._continuous_cfg is not None:
            low, high, dim = self._continuous_cfg
            return ContinuousSpace(low=low, high=high, dim=dim)
        return DiscreteSpace(n=len(self._action_map))

    def neutral_action(self):
        """RBTA/safe-mode action: zero vector (continuous) or stay index (discrete).

        Continuous envs must not use ``stay_action`` (int) with ``env.step`` —
        gymnasium expects shape ``(dim,)``.
        """
        if self._continuous_cfg is not None:
            dim = int(self._continuous_cfg[2])
            return np.zeros(dim, dtype=np.float32)
        return int(self.stay_action)

    def get_goal_reference(self):
        """Homeostatic reference state for goal-directed continuous control.

        Returns the task-specific goal reference when set via
        ``apply_task_layout``; otherwise falls back to the default:

        - Pendulum-v1: upright balanced (theta=0 → [1, 0, 0]).
        - Reacher-v5: fingertip on target (obs with last 2 dims zeroed).
        - Other envs: None.
        """
        if self._task_goal_reference is not None:
            return self._task_goal_reference
        if self.env_name == "Pendulum-v1":
            return np.array([1.0, 0.0, 0.0], dtype=np.float32)
        if self.env_name == "Reacher-v5" and self._last_obs is not None:
            ref = self._last_obs.copy()
            ref[-2:] = 0.0
            return ref
        return None

    def step(self, action) -> Tuple[np.ndarray, float, bool, dict]:
        """Execute an action in the MuJoCo environment.

        Args:
            action: Discrete int index (discrete envs) OR a continuous
                np.ndarray (continuous envs — Phase 6 / A3, Pendulum-v1).
                The continuous vector is passed straight to gymnasium; the
                discrete index is mapped through `_action_map`.

        Returns:
            (observation, reward, terminal, info) tuple compatible
            with EnvironmentProtocol. Invalid observations are returned
            unchanged for rejection by the cycle, never cached or scored.
        """
        if self._continuous_cfg is not None:
            continuous_action = np.asarray(action, dtype=np.float32)
        else:
            continuous_action = self._action_map[action]
        with self._sim_lock:
            obs, reward, terminated, truncated, info = self._env.step(continuous_action)
        terminal = terminated or truncated

        info = dict(info)
        values, reason = validate_observation(obs, self.get_state_dim())
        self.observation_stale = values is None
        if values is None:
            info["observation_error"] = reason
            info["goal_reached"] = False
            return obs, float(reward), bool(terminal), info
        obs = values
        self._last_obs = obs

        # Goal-reached: default False. Reacher uses tip→target distance.
        # Cosine vs get_goal_reference() is reserved for explicit task layouts
        # (forgetting benchmark) — default Reacher tip-zeroed refs are nearly
        # identical to obs and falsely report goal_reached on every step.
        info.setdefault("goal_reached", False)
        if self._task_goal_reference is not None:
            ref = self._task_goal_reference
            min_d = min(len(obs), len(ref))
            o = obs[:min_d]
            r = ref[:min_d]
            o_norm = float(np.linalg.norm(o))
            r_norm = float(np.linalg.norm(r))
            if o_norm > 1e-8 and r_norm > 1e-8:
                cos_sim = float(np.dot(o, r) / (o_norm * r_norm))
                info["goal_reached"] = bool(cos_sim > self._task_goal_threshold)
        elif self.env_name == "Reacher-v5" and len(obs) >= 2:
            tip_err = float(np.linalg.norm(obs[-2:]))
            tip_thr = float(getattr(self, "_tip_goal_threshold", 0.05))
            info["goal_reached"] = bool(tip_err < tip_thr)
        elif self.env_name == "Pendulum-v1" and len(obs) >= 1:
            # Upright: cos(θ) ≈ obs[0] near +1.
            info["goal_reached"] = bool(float(obs[0]) > 0.95)

        return obs, float(reward), bool(terminal), info

    def reset(self, seed: Optional[int] = None) -> np.ndarray:
        """Reset the MuJoCo environment.

        Args:
            seed: Optional seed for reproducibility.

        Returns:
            Initial observation vector (cached for _get_observation()).
        """
        with self._sim_lock:
            obs, info = self._env.reset(seed=seed or self._seed)
        values, reason = validate_observation(obs, self.get_state_dim())
        self.observation_stale = values is None
        if values is None:
            raise ValueError(f"Invalid reset observation: {reason}")
        self._last_obs = values
        return values

    def get_state_dim(self) -> int:
        """Return the dimensionality of the MuJoCo observation vector."""
        return int(self._env.observation_space.shape[0])

    def get_dim_names(self) -> List[str]:
        """Human-readable obs dim labels for Reacher (10-d default)."""
        n = self.get_state_dim()
        defaults = ["cθ₀", "sθ₀", "cθ₁", "sθ₁", "ẋ₀", "ẋ₁", "ẋ₂", "ẋ₃", "tip_x", "tip_y"]
        if n <= len(defaults):
            return defaults[:n]
        return defaults + [f"d{i}" for i in range(len(defaults), n)]

    def close(self) -> None:
        """Release MuJoCo simulation resources."""
        with self._sim_lock:
            self._env.close()

    # ── Internal methods called by CognitiveCycle ────────────

    def _get_observation(self) -> np.ndarray:
        """Get the last observation without stepping the simulation.

        Called by CognitiveCycle.step() Step 0 (ASI sanitisation)
        *before* action selection and env.step(). Returns the most
        recent valid observation, which may be marked stale.

        This implements a standard temporal-difference loop:
          predict(s_t) → select action → observe s_{t+1} → learn
        where s_t is the cached observation from the prior cycle.
        """
        return self._last_obs

    # ── Private helpers ──────────────────────────────────────

    def _build_action_map(self) -> Dict[int, np.ndarray]:
        """Build the discrete-to-continuous action mapping.

        Returns:
            Dict mapping discrete action index → continuous action vector.

        Raises:
            ValueError: If the environment ID is not recognised and
                no catch-all handler applies.
        """
        if self.env_name in self._ACTION_MAPS:
            return dict(self._ACTION_MAPS[self.env_name])
        elif "Reacher" in self.env_name:
            return dict(self._REACHER_ACTIONS)
        else:
            raise ValueError(
                f"Unknown environment '{self.env_name}'. "
                f"Add an action map to _ACTION_MAPS or _REACHER_ACTIONS."
            )

    def _find_stay_action(self) -> int:
        """Find the index of the 'do nothing' (STAY) action.

        Searches action names for a label containing 'STAY'. If not
        found, falls back to the middle action index (intended as
        the neutral action in symmetric action sets).

        Returns:
            Integer index of the stay action.
        """
        names = self.get_action_names()
        for i, name in enumerate(names):
            if "STAY" in name.upper():
                return i
        # Fallback: middle action (symmetric sets have neutral in the middle)
        return len(names) // 2

    # ── Stub properties for grid-world compatibility ─────────

    @property
    def agent_pos(self) -> Tuple[int, int]:
        """Stub — MuJoCo environments don't have grid positions.

        The cognitive cycle's _compute_distance_gain() checks for
        hasattr(env, 'grid') and hasattr(env, 'WALL') before accessing
        agent_pos, so this stub is never used for distance calculations.
        Required only for attribute existence.
        """
        return (0, 0)

    @property
    def grid(self) -> np.ndarray:
        """Stub — triggers the non-grid fallback in _compute_distance_gain()."""
        return np.zeros((1, 1), dtype=np.int32)

    @property
    def WALL(self) -> int:
        """Stub — pairs with grid stub for attribute existence check."""
        return -1

    def __repr__(self) -> str:
        return (
            f"MuJoCoSimpleEnv(env_name={self.env_name!r}, "
            f"state_dim={self.get_state_dim()}, "
            f"actions={self.action_space_size})"
        )
