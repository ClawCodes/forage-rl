"""Base agent class with shared functionality."""

from abc import ABC, abstractmethod

import numpy as np
from numpy.typing import ArrayLike

from forage_rl.config import DefaultParams
from forage_rl.environments import Maze
from forage_rl.types import RunDataset, Trajectory

from .q_table import QTable


class BaseAgent(ABC):
    """Base class for reinforcement learning agents."""

    def __init__(
        self,
        maze: Maze,
        beta: float = DefaultParams.BETA,
        seed: int | None = None,
    ) -> None:
        beta_value = float(beta)
        if not np.isfinite(beta_value):
            raise ValueError(f"beta must be finite, got {beta!r}.")

        self.maze = maze
        self.beta = beta_value
        self.rng = np.random.default_rng(seed)

    def boltzmann_action_probs(self, q_values: ArrayLike) -> np.ndarray:
        """Compute Boltzmann (softmax) action probabilities."""
        try:
            q_array = np.asarray(q_values, dtype=float)
        except (TypeError, ValueError) as exc:
            raise ValueError("q_values must be numeric action values.") from exc

        if q_array.ndim != 1:
            raise ValueError(f"q_values must be a 1D array, got shape {q_array.shape}.")
        if q_array.size == 0:
            raise ValueError("q_values must contain at least one action value.")
        if not np.all(np.isfinite(q_array)):
            raise ValueError("q_values must contain only finite values.")

        scaled_q_values = q_array * self.beta
        scaled_q_values -= np.max(scaled_q_values)
        exp_values = np.exp(scaled_q_values)
        return exp_values / np.sum(exp_values)

    def choose_action_boltzmann(self, q_values: ArrayLike) -> int:
        """Choose action using Boltzmann exploration."""
        action_probs = self.boltzmann_action_probs(q_values)
        return int(self.rng.choice(len(action_probs), p=action_probs))

    def next_time_spent(self, state: int, next_state: int, time_spent: int) -> int:
        """Return the next consecutive-decision count for time-spent agents."""
        if state != next_state:
            return 0
        return min(time_spent + 1, self.maze.horizon - 1)

    @abstractmethod
    def simulate(self, trajectory: Trajectory) -> list[float]:
        """Evaluate one episode under this agent's learning rule."""
        ...

    @abstractmethod
    def train(self, verbose: bool = True) -> RunDataset:
        """Train the agent on the provided maze and return one run dataset."""
        ...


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


def ensure_time_spent_compatible(maze: Maze, *, consumer: str) -> None:
    """Reject explicit transition-duration specs for time-spent based algorithms."""
    if maze.maze_spec.uses_transition_durations:
        raise ValueError(
            f"{consumer} does not support maze specs with explicit transition durations "
            "because it models time_spent as consecutive same-state decisions rather "
            "than elapsed transition duration."
        )
