"""Shared recurrent Q-learning agents for Elman, GRU, and LSTM cells."""

from __future__ import annotations

from collections import deque
from typing import Final, TypedDict

from forage_rl.agents.base import BaseNeuralAgent
from forage_rl.config import DefaultParams
from forage_rl.utils.validation import require_non_negative_int, require_positive_int

_RECURRENT_CORES: Final[dict[str, str]] = {
    "elman": "RNN",
    "gru": "GRU",
    "lstm": "LSTM",
}


def build_recurrent_q_module(
    nn,
    feature_dim: int,
    num_actions: int,
    *,
    recurrent_core: str,
    hidden_size: int,
    num_layers: int,
):
    """Build a recurrent Q-network: a recurrent core followed by a linear head."""
    if recurrent_core not in _RECURRENT_CORES:
        raise ValueError(
            f"Unsupported recurrent core {recurrent_core!r}; expected one of "
            f"{', '.join(sorted(_RECURRENT_CORES))}."
        )

    class RecurrentQNetworkModule(nn.Module):
        def __init__(self):
            super().__init__()
            recurrent_cls = getattr(nn, _RECURRENT_CORES[recurrent_core])
            self.recurrent = recurrent_cls(
                feature_dim,
                hidden_size,
                num_layers=num_layers,
                batch_first=True,
            )
            self.head = nn.Linear(hidden_size, num_actions)

        def forward(self, inputs, hidden=None):
            outputs, hidden = self.recurrent(inputs, hidden)
            q_values = self.head(outputs)
            return q_values, hidden

    return RecurrentQNetworkModule()


class SampledRecurrentWindow(TypedDict):
    """Contiguous replay window with the first loss-bearing timestep index."""

    steps: list[dict[str, object]]
    loss_start_index: int


class RecurrentQAgent(BaseNeuralAgent):
    """Shared recurrent Q-agent with sequence replay over full episodes."""

    recurrent_core: str

    def __init__(
        self,
        maze,
        *,
        sequence_length: int = DefaultParams.RECURRENT_SEQUENCE_LENGTH,
        burn_in: int = DefaultParams.RECURRENT_BURN_IN,
        recurrent_hidden_size: int = DefaultParams.RECURRENT_HIDDEN_SIZE,
        recurrent_num_layers: int = DefaultParams.RECURRENT_NUM_LAYERS,
        **kwargs,
    ):
        require_positive_int("sequence_length", sequence_length)
        require_non_negative_int("burn_in", burn_in)
        require_positive_int("recurrent_hidden_size", recurrent_hidden_size)
        require_positive_int("recurrent_num_layers", recurrent_num_layers)
        self.sequence_length = sequence_length
        self.burn_in = burn_in
        self.recurrent_hidden_size = recurrent_hidden_size
        self.recurrent_num_layers = recurrent_num_layers
        super().__init__(maze, **kwargs)
        self.replay_buffer = deque(maxlen=self.replay_capacity)
        self.current_episode: list[dict[str, object]] = []
        self.hidden = None

    def _build_model(self):
        return build_recurrent_q_module(
            self.nn,
            self.feature_dim,
            self.maze.num_actions,
            recurrent_core=self.recurrent_core,
            hidden_size=self.recurrent_hidden_size,
            num_layers=self.recurrent_num_layers,
        )

    def _predict_q_values(self, model, feature, hidden=None):
        q_values, hidden = model(feature.view(1, 1, -1), hidden)
        return q_values.squeeze(0).squeeze(0), hidden

    def _policy_q_values(self, feature):
        q_values, self.hidden = self.q_values_for_feature(feature, self.hidden)
        return q_values

    def _begin_episode(self) -> None:
        """Reset the hidden state and live-episode buffer at episode start."""
        self.hidden = None
        self.current_episode = []

    def _end_episode(self) -> None:
        """Commit the finished episode to replay and clear hidden state."""
        self._finalize_episode()

    def _store_step(
        self,
        state: int,
        time_spent: int,
        prev_action: int | None,
        prev_reward: float,
        action: int,
        reward: float,
        next_state: int,
        next_time_spent: int,
        done: bool,
    ) -> None:
        self.current_episode.append(
            {
                "state": int(state),
                "time_spent": int(time_spent),
                "prev_action": None if prev_action is None else int(prev_action),
                "prev_reward": float(prev_reward),
                "action": int(action),
                "reward": float(reward),
                "next_state": int(next_state),
                "next_time_spent": int(next_time_spent),
                "done": bool(done),
            }
        )

    def _finalize_episode(self) -> None:
        if self.current_episode:
            self.replay_buffer.append(list(self.current_episode))
            self.current_episode = []
        self.hidden = None

    def _replay_sources(self) -> list[list[dict[str, object]]]:
        """Return finalized episodes plus the live episode prefix when available."""
        episodes = list(self.replay_buffer)
        if self.current_episode:
            episodes.append(self.current_episode)
        return episodes

    def _sample_window_from_episode(
        self,
        episode: list[dict[str, object]],
        *,
        learn_start: int | None = None,
    ) -> SampledRecurrentWindow:
        """Return one contiguous replay window plus the post-burn-in loss start."""
        if not episode:
            return {"steps": [], "loss_start_index": 0}

        learn_len = self.sequence_length
        episode_len = len(episode)
        if episode_len <= learn_len:
            sampled_learn_start = 0
            learn_end = episode_len
        else:
            max_learn_start = episode_len - learn_len
            if learn_start is None:
                sampled_learn_start = int(self.rng.integers(0, max_learn_start + 1))
            else:
                if learn_start < 0 or learn_start > max_learn_start:
                    raise ValueError(
                        "learn_start must index a full learn window within the episode, "
                        f"got learn_start={learn_start}, episode_len={episode_len}, "
                        f"sequence_length={learn_len}."
                    )
                sampled_learn_start = int(learn_start)
            learn_end = sampled_learn_start + learn_len

        context_start = max(0, sampled_learn_start - self.burn_in)
        return {
            "steps": list(episode[context_start:learn_end]),
            "loss_start_index": sampled_learn_start - context_start,
        }

    def _sample_windows(self) -> list[SampledRecurrentWindow]:
        replay_sources = self._replay_sources()
        if not replay_sources:
            return []

        windows: list[SampledRecurrentWindow] = []
        episode_indices = self.rng.integers(
            0,
            len(replay_sources),
            size=self.batch_size,
        )
        for episode_index in episode_indices:
            episode = replay_sources[int(episode_index)]
            if not episode:
                continue
            windows.append(self._sample_window_from_episode(episode))
        return windows

    def _build_batch_tensors(self, windows: list[SampledRecurrentWindow]):
        max_length = max(len(window["steps"]) for window in windows)
        batch_size = len(windows)
        features = self.torch.zeros(
            (batch_size, max_length, self.feature_dim),
            dtype=self.torch.float32,
            device=self.torch_device,
        )
        next_features = self.torch.zeros_like(features)
        next_state_ids = self.torch.zeros(
            (batch_size, max_length),
            dtype=self.torch.long,
            device=self.torch_device,
        )
        actions = self.torch.zeros(
            (batch_size, max_length),
            dtype=self.torch.long,
            device=self.torch_device,
        )
        rewards = self.torch.zeros(
            (batch_size, max_length),
            dtype=self.torch.float32,
            device=self.torch_device,
        )
        dones = self.torch.zeros(
            (batch_size, max_length),
            dtype=self.torch.float32,
            device=self.torch_device,
        )
        loss_mask = self.torch.zeros_like(rewards)

        for row_index, window in enumerate(windows):
            steps = window["steps"]
            loss_start_index = int(window["loss_start_index"])
            for step_index, item in enumerate(steps):
                features[row_index, step_index] = self.encode_feature_tensor(
                    int(item["state"]),
                    int(item["time_spent"]),
                    prev_action=item["prev_action"],
                    prev_reward=float(item["prev_reward"]),
                )
                next_features[row_index, step_index] = self.encode_feature_tensor(
                    int(item["next_state"]),
                    int(item["next_time_spent"]),
                    prev_action=int(item["action"]),
                    prev_reward=float(item["reward"]),
                )
                next_state_ids[row_index, step_index] = int(item["next_state"])
                actions[row_index, step_index] = int(item["action"])
                rewards[row_index, step_index] = float(item["reward"])
                dones[row_index, step_index] = float(item["done"])
                if step_index >= loss_start_index:
                    loss_mask[row_index, step_index] = 1.0

        return (
            features,
            next_features,
            next_state_ids,
            actions,
            rewards,
            dones,
            loss_mask,
        )

    def _train_from_replay(self) -> None:
        if self.training_steps < self.batch_size:
            return

        windows = self._sample_windows()
        if not windows:
            return

        (
            features,
            next_features,
            next_state_ids,
            actions,
            rewards,
            dones,
            loss_mask,
        ) = self._build_batch_tensors(windows)
        q_values, _ = self.q_network(features)
        selected_q = q_values.gather(2, actions.unsqueeze(-1)).squeeze(-1)

        with self.torch.no_grad():
            target_q_values, _ = self.target_network(next_features)
            next_max = self.masked_max_q_values(
                target_q_values,
                next_state_ids.detach().cpu().numpy(),
            )
            targets = rewards + self.gamma * (1.0 - dones) * next_max

        if float(loss_mask.sum().item()) <= 0.0:
            return

        losses = self.loss_fn(selected_q, targets) * loss_mask
        denom = self.torch.clamp(loss_mask.sum(), min=1.0)
        loss = losses.sum() / denom
        self.optimizer.zero_grad()
        loss.backward()
        self.clip_gradients()
        self.optimizer.step()


class ElmanAgent(RecurrentQAgent):
    """Recurrent Q-agent with a simple Elman RNN core."""

    agent_name = "elman"
    recurrent_core = "elman"


class GRUAgent(RecurrentQAgent):
    """Recurrent Q-agent with a GRU core."""

    agent_name = "gru"
    recurrent_core = "gru"


class LSTMAgent(RecurrentQAgent):
    """Recurrent Q-agent with an LSTM core."""

    agent_name = "lstm"
    recurrent_core = "lstm"
