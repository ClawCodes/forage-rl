"""Shared reward-estimate helper for tabular agents."""

from forage_rl.agents.q_table import QTable


def update_running_average(
    r_table: QTable,
    count: QTable,
    state: int,
    action: int,
    reward: float,
    time_spent: int = 0,
) -> None:
    """Update a sample-average reward estimate in place: r ← r + (reward − r) / n.

    ``count`` tracks the visit count n for each (state, action, time) cell and
    ``r_table`` holds the running mean. Both agents that learn rewards from
    experience (MBRL and the Successor-Representation agents) share this update.
    """
    count.update(state, action, 1.0, time_spent)
    n = count.get(state, action, time_spent)
    delta = (reward - r_table.get(state, action, time_spent)) / n
    r_table.update(state, action, delta, time_spent)
