"""Helpers for agents that model time as dwell count."""

from forage_rl.environments import Maze


def ensure_dwell_time_compatible(maze: Maze, *, consumer: str) -> None:
    """Reject duration-based mazes for dwell-time based algorithms."""
    if maze.maze_spec.uses_transition_durations:
        raise ValueError(
            f"{consumer} does not support maze specs with explicit transition durations "
            "because it models time_spent as consecutive same-state decisions rather "
            "than elapsed transition duration."
        )


def next_dwell_time(
    state: int,
    next_state: int,
    time_spent: int,
    *,
    horizon: int,
) -> int:
    """Return the next consecutive same-state decision count."""
    if state != next_state:
        return 0
    return min(time_spent + 1, horizon - 1)
