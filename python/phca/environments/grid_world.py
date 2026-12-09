"""
Grid-World Environment — Phase 3.1 Benchmark Environment.

A configurable 2D grid-world for testing the PHCA cognitive cycle.
Agent navigates from start to goal using 5 discrete actions (N/S/E/W/STAY).

Supports 3 grid sizes: 5×5, 10×10, 20×20.

Cross-ref: Playbook §D.1, PHCA-3.1-002
"""

from __future__ import annotations

import threading
import numpy as np
from typing import Literal

from phca.logging import logger, _log

# Action mappings
Action = Literal[0, 1, 2, 3, 4]
ACTION_NAMES = ["MOVE_N", "MOVE_S", "MOVE_E", "MOVE_W", "STAY"]
ACTION_DELTAS = [
    (-1, 0),  # MOVE_N
    (1, 0),   # MOVE_S
    (0, 1),   # MOVE_E
    (0, -1),  # MOVE_W
    (0, 0),   # STAY
]


def goal_pursuit_obstacles(seed: int, size: int = 5) -> list[tuple[int, int]]:
    """Walls forming a vertical barrier with one gap, plus two random blocks.

    Deterministic for a given seed. Used by the causal evaluation harness and
    by the RBTA bound tests so both exercise the same layout.
    """
    rng = np.random.RandomState(seed)
    obstacles: list[tuple[int, int]] = []
    gap_row = int(rng.randint(0, size))
    mid_col = max(1, size // 2)
    for row in range(size):
        if row != gap_row:
            obstacles.append((row, mid_col))
    for _ in range(2):
        row, col = (int(x) for x in rng.randint(0, size, size=2))
        if (row, col) not in obstacles:
            obstacles.append((row, col))
    return obstacles


class GridWorld:
    """
    A 2D grid-world environment.

    The agent perceives its current cell type (one-hot encoded) plus
    a local 3×3 neighborhood view. The goal is to reach the target cell.

    Attributes:
        size: Grid dimensions (size × size).
        grid: size × size integer array (0=empty, 1=wall, 2=goal, 3=hazard).
        agent_pos: Current (row, col) position of the agent.
        goal_pos: (row, col) position of the goal.
        step_count: Number of steps taken in current episode.
        max_steps: Maximum steps before episode termination.
    """

    # Cell types
    EMPTY = 0
    WALL = 1
    GOAL = 2
    HAZARD = 3

    def __init__(
        self,
        size: int = 10,
        obstacles: list[tuple[int, int]] | None = None,
        seed: int = 42,
        action_slip: float = 0.0,
        maze: bool = False,
        partial_obs_radius: int | None = None,
    ):
        """
        Initialize the grid-world.

        Args:
            size: Grid dimensions (size × size). Must be 5, 10, or 20.
            obstacles: List of (row, col) wall positions. If None, random walls generated.
            seed: Random seed for reproducibility.
            action_slip: Probability [0,1] that action is replaced with STAY.
            maze: If True, generate maze-like walls instead of random density.
            partial_obs_radius: If set (>0), walls are remembered within a square
                radius and the goal becomes known within Manhattan distance. The
                local 3x3 view remains visible. None gives full observability.
        """
        if size not in (5, 10, 20):
            raise ValueError(f"size must be 5, 10, or 20, got {size}")
        self.size = size
        self.rng = np.random.RandomState(seed)
        self.max_steps = size * size * 4
        self.action_slip = float(np.clip(action_slip, 0.0, 1.0))
        self.maze = maze
        self.partial_obs_radius = partial_obs_radius

        # Initialize empty grid
        self.grid = np.zeros((size, size), dtype=np.int32)

        # Place walls
        if obstacles is not None:
            for r, c in obstacles:
                self.grid[r, c] = self.WALL
        elif maze:
            self._generate_maze_walls()
        else:
            self._generate_random_walls()

        # Place goal at a random empty cell
        empty_cells = self._get_empty_cells()
        self.goal_pos = tuple(empty_cells[self.rng.randint(len(empty_cells))])
        self.grid[self.goal_pos] = self.GOAL

        # Agent starts at a random empty cell (not goal)
        start_cells = [c for c in empty_cells if c != self.goal_pos]
        self.start_pos = tuple(start_cells[self.rng.randint(len(start_cells))])
        self.agent_pos = self.start_pos
        self.step_count = 0

        # Partial observability tracking
        self._known_walls = np.zeros((size, size), dtype=bool)
        self._observed_cells = np.zeros((size, size), dtype=bool)
        self._goal_seen = False
        if partial_obs_radius is not None:
            self._reveal_around(self.agent_pos)

        # Thread-safety lock for async cycle (Feature 1)
        self._env_lock = threading.Lock()

        _log(logger, "info", "grid_world.init", size=size, start=self.start_pos, goal=self.goal_pos)

    def _generate_random_walls(self, wall_density: float = 0.15):
        """Place random walls with the given density."""
        for r in range(self.size):
            for c in range(self.size):
                if self.rng.random() < wall_density:
                    self.grid[r, c] = self.WALL

    def _generate_maze_walls(self) -> None:
        """Place maze-like barrier walls with gaps for navigation tests."""
        mid = max(1, self.size // 2)
        gap_row = int(self.rng.randint(0, self.size))
        for r in range(self.size):
            if r != gap_row:
                self.grid[r, mid] = self.WALL
        for _ in range(max(1, self.size // 5)):
            r, c = int(self.rng.randint(0, self.size)), int(self.rng.randint(0, self.size))
            if self.grid[r, c] == self.EMPTY:
                self.grid[r, c] = self.WALL

    def _get_empty_cells(self) -> list[tuple[int, int]]:
        """Return list of (row, col) for cells that are not walls."""
        return [(r, c) for r in range(self.size) for c in range(self.size)
                if self.grid[r, c] != self.WALL]

    def _reveal_around(self, pos: tuple[int, int]) -> None:
        if self.partial_obs_radius is None:
            return
        r, c = pos
        radius = self.partial_obs_radius
        for dr in range(-radius, radius + 1):
            for dc in range(-radius, radius + 1):
                nr, nc = r + dr, c + dc
                if 0 <= nr < self.size and 0 <= nc < self.size:
                    self._observed_cells[nr, nc] = True
                    if self.grid[nr, nc] == self.WALL:
                        self._known_walls[nr, nc] = True
        gr, gc = self.goal_pos
        if abs(r - gr) + abs(c - gc) <= radius:
            self._goal_seen = True

    def reset(self, seed: int | None = None) -> np.ndarray:
        with self._env_lock:
            if seed is not None:
                self.rng = np.random.RandomState(seed)
            self.agent_pos = self.start_pos
            self.step_count = 0
            self._known_walls.fill(False)
            self._observed_cells.fill(False)
            self._goal_seen = False
            if self.partial_obs_radius is not None:
                self._reveal_around(self.agent_pos)
            return self._get_observation()

    def step(self, action: int) -> tuple[np.ndarray, float, bool, dict]:
        """
        Execute an action in the environment.

        Args:
            action: 0=NORTH, 1=SOUTH, 2=EAST, 3=WEST, 4=STAY

        Returns:
            (next_state, reward, terminal, info)
        """
        with self._env_lock:
            if not (0 <= action <= 4):
                raise ValueError(f"Invalid action {action}")

            if self.action_slip > 0.0 and self.rng.random() < self.action_slip:
                action = 4  # STAY

            dr, dc = ACTION_DELTAS[action]
            new_r = self.agent_pos[0] + dr
            new_c = self.agent_pos[1] + dc

            # Check bounds and walls
            if (0 <= new_r < self.size and 0 <= new_c < self.size
                    and self.grid[new_r, new_c] != self.WALL):
                self.agent_pos = (new_r, new_c)
            if self.partial_obs_radius is not None:
                self._reveal_around(self.agent_pos)

            self.step_count += 1

            # Compute reward
            at_goal = self.agent_pos == self.goal_pos
            at_hazard = self.grid[self.agent_pos] == self.HAZARD
            reward = 1.0 if at_goal else -0.5 if at_hazard else -0.01

            # Terminal condition (not on goal — cognitive architecture doesn't reset on achievement)
            terminal = self.step_count >= self.max_steps

            info = {
                "agent_pos": self.agent_pos,
                "steps": self.step_count,
                "goal_reached": at_goal,
                "hazard_hit": at_hazard,
            }

            return self._get_observation(), reward, terminal, info

    def _get_observation(self) -> np.ndarray:
        """
        Compute the state vector for the current timestep.

        Returns a flattened representation:
          - One-hot encoded agent position (size × size values: 1 for agent, 0 elsewhere)
          - One-hot encoded goal position
          - One-hot encoded walls
          - Local 3×3 neighborhood centered on agent

        Total dimensionality: size² + size² + size² + 9
        """
        r, c = self.agent_pos

        agent_map = np.zeros((self.size, self.size), dtype=np.float32)
        agent_map[r, c] = 1.0

        goal_map = np.zeros((self.size, self.size), dtype=np.float32)
        if self.partial_obs_radius is None or self._goal_seen:
            gr, gc = self.goal_pos
            goal_map[gr, gc] = 1.0

        wall_map = np.zeros((self.size, self.size), dtype=np.float32)
        if self.partial_obs_radius is None:
            wall_map = (self.grid == self.WALL).astype(np.float32)
        else:
            wall_map[self._known_walls] = 1.0

        # Local 3×3 neighborhood
        local_view = np.zeros((3, 3), dtype=np.float32)
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                nr, nc = r + dr, c + dc
                if 0 <= nr < self.size and 0 <= nc < self.size:
                    local_view[dr + 1, dc + 1] = float(self.grid[nr, nc])

        observation = np.concatenate([
            agent_map.ravel(),
            goal_map.ravel(),
            wall_map.ravel(),
            local_view.ravel(),
        ]).astype(np.float32)

        return observation

    def render(self) -> str:
        """Return an ASCII visualization of the current grid."""
        lines = []
        lines.append(f"Step {self.step_count} / {self.max_steps}")
        lines.append("+" + "---+" * self.size)
        for r in range(self.size):
            row = "|"
            for c in range(self.size):
                if (r, c) == self.agent_pos:
                    row += " A "
                elif (r, c) == self.goal_pos:
                    row += " G "
                elif self.grid[r, c] == self.WALL:
                    row += "███"
                elif self.grid[r, c] == self.HAZARD:
                    row += " H "
                else:
                    row += "   "
                row += "|"
            lines.append(row)
            lines.append("+" + "---+" * self.size)
        return "\n".join(lines)

    def get_state_dim(self) -> int:
        """Get the dimensionality of the state vector."""
        return self.size * self.size * 3 + 9

    def get_dim_names(self) -> list[str]:
        """Human-readable labels for the flattened GridWorld observation."""
        n = self.size
        names: list[str] = []
        for prefix in ("agent", "goal", "wall"):
            for r in range(n):
                for c in range(n):
                    names.append(f"{prefix}[{r},{c}]")
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                names.append(f"local[{dr:+d},{dc:+d}]")
        return names

    @property
    def action_space_size(self) -> int:
        return 5

    @property
    def stay_action(self) -> int:
        """Return the index of the STAY action (last action)."""
        return 4

    def get_possible_actions(self) -> list[str]:
        return list(ACTION_NAMES)

    def get_action_names(self) -> list[str]:
        return list(ACTION_NAMES)

    def get_action_space(self):
        from phca.config import DiscreteSpace

        return DiscreteSpace(n=self.action_space_size)

    def get_observation(self) -> np.ndarray:
        """Public observation accessor (EnvironmentProtocol).

        Returns the current state vector without stepping the simulation.
        Delegates to ``_get_observation()``.
        """
        return self._get_observation()

    def get_action_deltas(self) -> dict[str, tuple[int, int]]:
        """Return mapping of action names to (row_delta, col_delta)."""
        return dict(zip(ACTION_NAMES, ACTION_DELTAS))

    def neutral_action(self) -> int:
        return self.stay_action

    def get_goal_reference(self) -> None:
        return None

    @property
    def observed_grid(self) -> np.ndarray:
        if self.partial_obs_radius is None:
            return self.grid
        obs = self.grid.copy()
        obs[~self._known_walls] = self.EMPTY
        return obs

    def get_goal_position(self) -> tuple[int, int] | None:
        if self.partial_obs_radius is not None and not self._goal_seen:
            return None
        return self.goal_pos

    def apply_task_layout(
        self,
        goal_pos: tuple[int, int],
        obstacles: list[tuple[int, int]],
    ) -> None:
        """Apply a continual-learning task layout without agent notification.

        Resets walls, goal, and agent start position for the new layout.
        """
        self.grid.fill(self.EMPTY)
        for r, c in obstacles:
            if 0 <= r < self.size and 0 <= c < self.size:
                self.grid[r, c] = self.WALL
        gr, gc = goal_pos
        if 0 <= gr < self.size and 0 <= gc < self.size:
            self.goal_pos = (gr, gc)
            self.grid[self.goal_pos] = self.GOAL
        empty_cells = self._get_empty_cells()
        start_cells = [c for c in empty_cells if c != self.goal_pos]
        if start_cells:
            self.start_pos = tuple(start_cells[self.rng.randint(len(start_cells))])
        else:
            self.start_pos = (0, 0)
        self.agent_pos = self.start_pos
        self.step_count = 0
        self._known_walls.fill(False)
        self._observed_cells.fill(False)
        self._goal_seen = False
        if self.partial_obs_radius is not None:
            self._reveal_around(self.agent_pos)

    def relocate_goal(self) -> tuple[int, int]:
        """Move the goal to a new random empty cell (not a wall, not the agent cell).

        Used by the Level-2 dynamic-goal curriculum (Week 3) to force re-navigation
        so adaptation has real headroom. The cognitive cycle re-reads `goal_pos`
        every step (mdim_context + _compute_distance_gain), so no other wiring is
        needed. Returns the new goal position.
        """
        self.grid[self.goal_pos] = self.EMPTY
        empty = [c for c in self._get_empty_cells()
                 if c != tuple(self.agent_pos)]
        new_pos = tuple(empty[self.rng.randint(len(empty))])
        self.grid[new_pos] = self.GOAL
        self.goal_pos = new_pos
        self._goal_seen = False
        if self.partial_obs_radius is not None:
            self._reveal_around(self.agent_pos)
        return new_pos
