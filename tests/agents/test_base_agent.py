from typing import cast

import numpy as np
import pytest

from forage_rl.agents.base import BaseAgent, BaseTabularAgent
from forage_rl.agents.q_table import QTable
from forage_rl.environments import Maze


class _ConcreteAgent(BaseAgent):
    def simulate(self, trajectory):
        return []

    def train(self, verbose: bool = True):
        raise NotImplementedError


class _PolicyTable:
    def __init__(self, policy):
        self._policy = np.asarray(policy, dtype=int)

    def policy(self):
        return self._policy


class _TabularConcreteAgent(BaseTabularAgent):
    def __init__(self, maze: Maze, policy):
        super().__init__(maze, q_table=cast(QTable, _PolicyTable(policy)))

    def simulate(self, trajectory):
        return []

    def train(self, verbose: bool = True):
        raise NotImplementedError


def _agent(*, beta: float = 1.0) -> _ConcreteAgent:
    return _ConcreteAgent(Maze.from_spec("simple", seed=0), beta=beta, seed=0)


@pytest.mark.parametrize("beta", [np.nan, np.inf, -np.inf])
def test_base_agent_rejects_non_finite_beta(beta):
    with pytest.raises(ValueError, match="beta must be finite"):
        _agent(beta=beta)


@pytest.mark.parametrize(
    "q_values",
    [
        [],
        np.array([[1.0, 2.0]]),
        [1.0, np.nan],
        [1.0, np.inf],
        [1.0, -np.inf],
        ["not-a-number"],
    ],
)
def test_boltzmann_action_probs_rejects_invalid_q_values(q_values):
    with pytest.raises(ValueError, match="q_values"):
        _agent().boltzmann_action_probs(q_values)


def test_boltzmann_action_probs_remains_stable_for_large_values():
    action_probs = _agent().boltzmann_action_probs([1000.0, 1001.0])

    assert np.all(np.isfinite(action_probs))
    assert action_probs.sum() == pytest.approx(1.0)


def test_choose_action_boltzmann_accepts_array_like_values():
    action = _agent().choose_action_boltzmann([1.0, 2.0])

    assert action in {0, 1}


def test_tabular_print_policy_uses_action_labels_and_policy_shape(capsys):
    maze = Maze.from_spec("simple", seed=0)
    agent = _TabularConcreteAgent(maze, policy=[1])

    agent.print_policy()

    output = capsys.readouterr().out
    assert "Greedy Policy:" in output
    assert "Optimal Policy:" not in output
    assert "State 0: leave" in output
    assert "State 1:" not in output


def test_tabular_print_policy_limits_timed_policy_display(capsys):
    maze = Maze.from_spec("simple", seed=0)
    agent = _TabularConcreteAgent(maze, policy=[[0, 1, 1]])

    agent.print_policy(max_time_to_display=2)

    output = capsys.readouterr().out
    assert "  Time 0: stay" in output
    assert "  Time 1: leave" in output
    assert "  Time 2:" not in output
