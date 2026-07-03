import pytest

torch = pytest.importorskip("torch")

from forage_rl.agents import get_agent  # noqa: E402
from forage_rl.agents.registry import Agent  # noqa: E402
from forage_rl.environments import Maze  # noqa: E402


def test_neural_agent_rejects_unknown_init_mode():
    maze = Maze.from_spec("simple", seed=0)

    with pytest.raises(ValueError, match="init_mode"):
        get_agent(Agent.DQN, maze, init_mode="pretained", num_episodes=1, seed=0)


@pytest.mark.parametrize("gamma", [0.0, -0.1, 1.1, float("inf"), float("nan")])
def test_neural_agent_rejects_invalid_gamma(gamma):
    maze = Maze.from_spec("simple", seed=0)

    with pytest.raises(ValueError, match="gamma"):
        get_agent(Agent.DQN, maze, gamma=gamma, num_episodes=1, seed=0)


def test_pretrained_checkpoint_requires_existing_file(tmp_path):
    maze = Maze.from_spec("simple", seed=0)
    checkpoint_path = tmp_path / "missing.pt"

    with pytest.raises(FileNotFoundError, match="Checkpoint file does not exist"):
        get_agent(
            Agent.DQN,
            maze,
            init_mode="pretrained",
            checkpoint_path=checkpoint_path,
            num_episodes=1,
            seed=0,
        )


def test_load_checkpoint_rejects_directory_path(tmp_path):
    maze = Maze.from_spec("simple", seed=0)
    agent = get_agent(Agent.DQN, maze, num_episodes=1, seed=0)

    with pytest.raises(ValueError, match="must point to a file"):
        agent.load_checkpoint(tmp_path)


def test_load_checkpoint_rejects_non_mapping_payload(tmp_path):
    maze = Maze.from_spec("simple", seed=0)
    agent = get_agent(Agent.DQN, maze, num_episodes=1, seed=0)
    checkpoint_path = tmp_path / "bad.pt"
    torch.save(["not", "a", "checkpoint"], checkpoint_path)

    with pytest.raises(ValueError, match="must contain a mapping"):
        agent.load_checkpoint(checkpoint_path)


def test_load_checkpoint_rejects_missing_required_keys(tmp_path):
    maze = Maze.from_spec("simple", seed=0)
    agent = get_agent(Agent.DQN, maze, num_episodes=1, seed=0)
    checkpoint_path = tmp_path / "bad.pt"
    torch.save({"feature_schema_version": agent.feature_schema_version}, checkpoint_path)

    with pytest.raises(ValueError, match="missing required key"):
        agent.load_checkpoint(checkpoint_path)


def test_load_checkpoint_rejects_invalid_metadata_json(tmp_path):
    maze = Maze.from_spec("simple", seed=0)
    agent = get_agent(Agent.DQN, maze, num_episodes=1, seed=0)
    checkpoint_path = tmp_path / "checkpoint.pt"
    agent.save_checkpoint(checkpoint_path)
    checkpoint_path.with_suffix(".json").write_text("not json", encoding="utf-8")

    with pytest.raises(ValueError, match="not valid JSON"):
        agent.load_checkpoint(checkpoint_path)


@pytest.mark.parametrize(
    "agent_type",
    [Agent.DQN, Agent.ELMAN, Agent.GRU, Agent.LSTM],
)
def test_neural_agents_only_choose_valid_corridor_action(agent_type):
    maze = Maze.from_spec("simple_one_way", seed=0)
    agent = get_agent(agent_type, maze, num_episodes=1, seed=0)

    action = agent.choose_action(1, 0, prev_action=1, prev_reward=0.0)

    assert action == 1


def test_masked_max_q_values_ignores_invalid_corridor_actions():
    maze = Maze.from_spec("simple_one_way", seed=0)
    agent = get_agent(Agent.DQN, maze, num_episodes=1, seed=0)
    q_values = torch.tensor([[10.0, 1.0]], device=agent.torch_device)

    masked_max = agent.masked_max_q_values(q_values, [1])

    assert masked_max.shape == (1,)
    assert float(masked_max.item()) == pytest.approx(1.0)
