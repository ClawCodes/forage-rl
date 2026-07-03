"""Base agent class with shared functionality."""

from abc import ABC, abstractmethod

import numpy as np
from numpy.typing import ArrayLike

from forage_rl.config import DefaultParams
from forage_rl.environments import Maze
from forage_rl.types import RunDataset, Trajectory


class BaseAgent(ABC):
    """Common contract for all reinforcement-learning agents.

    The base class stores the environment, the Boltzmann inverse temperature
    used by shared action-selection helpers, and a seeded NumPy RNG. Agents must
    implement ``train`` to produce a run dataset from the current maze
    and ``simulate`` to score one trajectory under the agent's learning rule.
    """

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

    @abstractmethod
    def simulate(self, trajectory: Trajectory) -> list[float]:
        """Evaluate one episode under this agent's learning rule."""
        ...

    @abstractmethod
    def train(self, verbose: bool = True) -> RunDataset:
        """Train the agent on the provided maze and return one run dataset."""
        ...
