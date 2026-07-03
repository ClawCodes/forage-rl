import numpy as np
import pytest

pytest.importorskip("torch")

from forage_rl.agents import get_agent  # noqa: E402
from forage_rl.agents.context import NeuralContextMode  # noqa: E402
from forage_rl.agents.registry import Agent  # noqa: E402
from forage_rl.environments import Maze  # noqa: E402


@pytest.mark.parametrize(
    ("context_mode", "expected"),
    [
        (
            NeuralContextMode.OBSERVATION_ONLY,
            [0.0, 1.0],
        ),
        (
            NeuralContextMode.PREV_REWARD,
            [0.0, 1.0, 0.75],
        ),
        (
            NeuralContextMode.PREV_REWARD_TIME,
            [0.0, 1.0, 10.0 / 999.0, 0.75],
        ),
        (
            NeuralContextMode.PREV_ACTION_REWARD_TIME,
            [0.0, 1.0, 10.0 / 999.0, 0.75, 0.0, 1.0],
        ),
    ],
)
def test_encode_feature_array_matches_context_mode_schema(context_mode, expected):
    maze = Maze.from_spec("simple", seed=0)
    agent = get_agent(
        Agent.DQN,
        maze,
        context_mode=context_mode,
        num_episodes=1,
        seed=0,
    )

    feature = agent.encode_feature_array(
        state=1,
        time_spent=10,
        prev_action=1,
        prev_reward=0.75,
    )

    assert agent.feature_dim == len(expected)
    assert feature.shape == (len(expected),)
    assert feature.dtype == np.float32
    np.testing.assert_allclose(feature, np.asarray(expected, dtype=np.float32))


def test_encode_feature_array_uses_zero_prev_action_at_episode_start():
    maze = Maze.from_spec("simple", seed=0)
    agent = get_agent(
        Agent.DQN,
        maze,
        context_mode=NeuralContextMode.PREV_ACTION_REWARD_TIME,
        num_episodes=1,
        seed=0,
    )

    feature = agent.encode_feature_array(
        state=0,
        time_spent=0,
        prev_action=None,
        prev_reward=0.0,
    )

    np.testing.assert_array_equal(
        feature,
        np.asarray([1.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32),
    )


def test_encode_feature_array_clamps_normalized_time_to_horizon():
    maze = Maze.from_spec("simple", seed=0)
    agent = get_agent(
        Agent.DQN,
        maze,
        context_mode=NeuralContextMode.PREV_REWARD_TIME,
        num_episodes=1,
        seed=0,
    )

    feature = agent.encode_feature_array(
        state=0,
        time_spent=maze.horizon + 10,
        prev_reward=0.25,
    )

    np.testing.assert_array_equal(
        feature,
        np.asarray([1.0, 0.0, 1.0, 0.25], dtype=np.float32),
    )
