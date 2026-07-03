"""Helpers for agents that track local patch time."""


def next_time_spent(
    state: int,
    next_state: int,
    time_spent: int,
    *,
    horizon: int,
) -> int:
    """Return the next zero-based consecutive same-state decision count."""
    if state != next_state:
        return 0
    return min(time_spent + 1, horizon - 1)
