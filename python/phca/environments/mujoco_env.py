"""Headless Gymnasium Pendulum adapter for the cognitive cycle."""

from __future__ import annotations

import threading
from typing import Optional, Tuple

import gymnasium as gym
import numpy as np

from phca.config import ContinuousSpace


class MuJoCoSimpleEnv:
    """Legacy-named adapter supporting only Gymnasium's Pendulum-v1."""

    def __init__(
        self,
        env_name: str = "Pendulum-v1",
        seed: int = 42,
        render_mode: Optional[str] = None,
    ):
        if env_name != "Pendulum-v1":
            raise ValueError("Only Pendulum-v1 is supported")
        self.env_name = env_name
        self._env = gym.make(env_name, render_mode=render_mode)
        self._sim_lock = threading.RLock()
        self._seed = seed
        self.action_space_size = 1
        self.stay_action = 0
        self.size = 1
        self._task_goal_reference = None
        self._task_goal_threshold = 0.90
        obs, _ = self._env.reset(seed=seed)
        self._last_obs = obs.astype(np.float32)

    def apply_task_layout(self, task_params: dict) -> None:
        reference = task_params.get("goal_reference")
        self._task_goal_reference = (
            np.asarray(reference, dtype=np.float32) if reference is not None else None
        )
        self._task_goal_threshold = task_params.get("goal_threshold", 0.90)

    def get_possible_actions(self):
        return self.get_action_names()

    def get_observation(self) -> np.ndarray:
        return self._last_obs

    def _get_observation(self) -> np.ndarray:
        return self._last_obs

    def get_goal_position(self) -> None:
        return None

    def get_action_names(self):
        return ["τ"]

    def get_action_space(self):
        return ContinuousSpace(
            low=np.array([-2.0], dtype=np.float32),
            high=np.array([2.0], dtype=np.float32),
            dim=1,
        )

    def neutral_action(self):
        return np.zeros(1, dtype=np.float32)

    def get_goal_reference(self):
        if self._task_goal_reference is not None:
            return self._task_goal_reference
        return np.array([1.0, 0.0, 0.0], dtype=np.float32)

    def step(self, action) -> Tuple[np.ndarray, float, bool, dict]:
        continuous_action = np.asarray(action, dtype=np.float32)
        with self._sim_lock:
            obs, reward, terminated, truncated, info = self._env.step(continuous_action)
        obs = obs.astype(np.float32)
        if not np.all(np.isfinite(obs)):
            obs = np.nan_to_num(obs, nan=0.0, posinf=10.0, neginf=-10.0)
        self._last_obs = obs
        info = dict(info)
        info.setdefault("goal_reached", False)
        if self._task_goal_reference is not None:
            reference = self._task_goal_reference
            length = min(len(obs), len(reference))
            observation = obs[:length]
            reference = reference[:length]
            observation_norm = float(np.linalg.norm(observation))
            reference_norm = float(np.linalg.norm(reference))
            if observation_norm > 1e-8 and reference_norm > 1e-8:
                similarity = float(np.dot(observation, reference) / (observation_norm * reference_norm))
                info["goal_reached"] = bool(similarity > self._task_goal_threshold)
        else:
            info["goal_reached"] = bool(float(obs[0]) > 0.95)
        return obs, float(reward), bool(terminated or truncated), info

    def reset(self, seed: Optional[int] = None) -> np.ndarray:
        with self._sim_lock:
            obs, _ = self._env.reset(seed=seed or self._seed)
        self._last_obs = obs.astype(np.float32)
        return self._last_obs

    def get_state_dim(self) -> int:
        return int(self._env.observation_space.shape[0])

    def get_dim_names(self):
        return ["cos(theta)", "sin(theta)", "angular_velocity"]

    def close(self) -> None:
        with self._sim_lock:
            self._env.close()

    @property
    def agent_pos(self) -> Tuple[int, int]:
        return (0, 0)

    @property
    def grid(self) -> np.ndarray:
        return np.zeros((1, 1), dtype=np.int32)

    @property
    def WALL(self) -> int:
        return -1

    def __repr__(self) -> str:
        return (
            f"MuJoCoSimpleEnv(env_name={self.env_name!r}, "
            f"state_dim={self.get_state_dim()}, actions={self.action_space_size})"
        )
