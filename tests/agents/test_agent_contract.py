"""Contract tests exercised by every registered agent.

These guard the train()/simulate() contract during the rollout-driver refactor:
each registered agent must train into a well-formed RunDataset, score a trajectory
into one finite log-likelihood per transition, and behave deterministically under a
fixed seed. The concrete algorithm agents have no other direct unit coverage.
"""

import math

import numpy as np
import pytest

from forage_rl.agents.registry import get_agent, registered_agents
from forage_rl.environments import Maze
from forage_rl.types import RunDataset

_NUM_EPISODES = 3
_SEED = 0
# A short horizon keeps the per-step planners (MBRL, SR) fast while still
# exercising the time-aware rollout across multiple dwell steps.
_HORIZON = 20


def _maze() -> Maze:
    return Maze.from_spec("simple", seed=_SEED, horizon=_HORIZON)


def _make_agent(name):
    return get_agent(name, _maze(), num_episodes=_NUM_EPISODES, seed=_SEED)


@pytest.mark.parametrize("name", registered_agents(), ids=lambda n: n.value)
def test_train_returns_run_dataset_with_expected_episode_count(name):
    run_dataset = _make_agent(name).train(verbose=False)

    assert isinstance(run_dataset, RunDataset)
    assert len(run_dataset) == _NUM_EPISODES
    for trajectory in run_dataset.trajectories:
        assert len(trajectory) > 0


@pytest.mark.parametrize("name", registered_agents(), ids=lambda n: n.value)
def test_simulate_returns_finite_log_likelihood_per_transition(name):
    agent = _make_agent(name)
    run_dataset = agent.train(verbose=False)
    trajectory = run_dataset.trajectories[0]

    log_likelihoods = agent.simulate(trajectory)

    assert isinstance(log_likelihoods, list)
    assert len(log_likelihoods) == len(trajectory.transitions)
    assert all(math.isfinite(value) and value <= 0.0 for value in log_likelihoods)


@pytest.mark.parametrize("name", registered_agents(), ids=lambda n: n.value)
def test_training_is_deterministic_under_fixed_seed(name):
    first = _make_agent(name).train(verbose=False)
    second = _make_agent(name).train(verbose=False)

    assert len(first) == len(second)
    for left, right in zip(first.trajectories, second.trajectories):
        np.testing.assert_array_equal(left.to_numpy(), right.to_numpy())
