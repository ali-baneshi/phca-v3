"""BFS search for GridWorld navigation."""

from __future__ import annotations

from collections import deque
from typing import Any, List, Set, Tuple


def _neighbors(pos: Tuple[int, int], size: int, grid) -> List[Tuple[int, int, int]]:
    """Return (row, col, action) reachable from pos."""
    from phca.environments.grid_world import ACTION_DELTAS

    result = []
    for action, (dr, dc) in enumerate(ACTION_DELTAS):
        if action == 4:
            continue
        r, c = pos[0] + dr, pos[1] + dc
        if 0 <= r < size and 0 <= c < size and grid[r, c] != 1:
            result.append((r, c, action))
    return result


def bfs_action(env: Any, *, full_info: bool = True) -> int:
    """First BFS step using either full information or the observed map."""
    if full_info:
        agent_pos = tuple(env.true_agent_pos if hasattr(env, "true_agent_pos") else env.agent_pos)
        goal_pos = tuple(
            env.true_goal_pos if hasattr(env, "true_goal_pos") else env.get_goal_position() or env.goal_pos
        )
        grid = env.base.grid if hasattr(env, "base") else env.grid
    else:
        agent_pos = tuple(env.agent_pos)
        observed_goal = env.get_goal_position()
        if observed_goal is None:
            return getattr(env, "stay_action", 4)
        goal_pos = tuple(observed_goal)
        grid = getattr(env, "observed_grid", env.grid)
    size = env.size
    if agent_pos == goal_pos:
        return getattr(env, "stay_action", 4)
    queue: deque = deque([(agent_pos, [])])
    visited: Set[Tuple[int, int]] = {agent_pos}
    while queue:
        pos, path = queue.popleft()
        if pos == goal_pos:
            return path[0] if path else getattr(env, "stay_action", 4)
        for r, c, action in _neighbors(pos, size, grid):
            if (r, c) not in visited:
                visited.add((r, c))
                queue.append(((r, c), path + [action]))
    return getattr(env, "stay_action", 4)
