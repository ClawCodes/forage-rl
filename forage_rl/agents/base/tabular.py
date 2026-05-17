"""Shared base class for tabular agents."""

import numpy as np

from forage_rl.agents.q_table import QTable
from forage_rl.config import DefaultParams
from forage_rl.environments import Maze

from .core import BaseAgent


class TabularAgentBase(BaseAgent):
    """Base class for agents that expose a tabular Q-policy."""

    def __init__(
        self,
        maze: Maze,
        q_table: QTable,
        beta: float = DefaultParams.BETA,
        seed: int | None = None,
    ) -> None:
        super().__init__(maze, beta=beta, seed=seed)
        self.q_table = q_table

    def get_policy(self) -> np.ndarray:
        """Extract greedy policy from Q-table."""
        return self.q_table.policy()

    def print_policy(self, max_time_to_display: int = 6) -> None:
        """Print the current greedy policy for each represented state."""
        policy = self.get_policy()
        print("Greedy Policy:")

        if len(policy.shape) == 2:
            max_time = min(max_time_to_display, policy.shape[1])
            for s in range(policy.shape[0]):
                print(f"State {s}:")
                for t in range(max_time):
                    action_label = self.maze.get_action_label(int(policy[s, t]))
                    print(f"  Time {t}: {action_label}")
        else:
            for s in range(policy.shape[0]):
                action_label = self.maze.get_action_label(int(policy[s]))
                print(f"State {s}: {action_label}")
