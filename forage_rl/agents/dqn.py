"""Feed-forward DQN agent."""

from __future__ import annotations

from collections import deque

from forage_rl.agents.base import BaseNeuralAgent
from forage_rl.utils.validation import require_non_negative_int


class DQNAgent(BaseNeuralAgent):
    """DQN with replay, target networks, and Boltzmann action selection."""

    agent_name = "dqn"

    def __init__(
        self,
        maze,
        *,
        warmup_steps: int | None = None,
        **kwargs,
    ):
        super().__init__(maze, **kwargs)
        self.replay_buffer = deque(maxlen=self.replay_capacity)
        resolved_warmup_steps = (
            self.batch_size if warmup_steps is None else warmup_steps
        )
        require_non_negative_int("warmup_steps", resolved_warmup_steps)
        self.warmup_steps = int(resolved_warmup_steps)

    def _build_model(self):
        return self.nn.Sequential(
            self.nn.Linear(self.feature_dim, 64),
            self.nn.ReLU(),
            self.nn.Linear(64, 64),
            self.nn.ReLU(),
            self.nn.Linear(64, self.maze.num_actions),
        )

    def _predict_q_values(self, model, feature, hidden=None):
        del hidden
        q_values = model(feature.unsqueeze(0)).squeeze(0)
        return q_values

    def _policy_q_values(self, feature):
        return self.q_values_for_feature(feature)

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
        self.replay_buffer.append(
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

    def _build_batch_tensors(self, batch: list[dict[str, object]]):
        states = self.torch.stack(
            [
                self.encode_feature_tensor(
                    int(item["state"]),
                    int(item["time_spent"]),
                    prev_action=item["prev_action"],
                    prev_reward=float(item["prev_reward"]),
                )
                for item in batch
            ]
        )
        next_states = self.torch.stack(
            [
                self.encode_feature_tensor(
                    int(item["next_state"]),
                    int(item["next_time_spent"]),
                    prev_action=int(item["action"]),
                    prev_reward=float(item["reward"]),
                )
                for item in batch
            ]
        )
        actions = self.torch.tensor(
            [item["action"] for item in batch],
            device=self.torch_device,
            dtype=self.torch.long,
        )
        rewards = self.torch.tensor(
            [item["reward"] for item in batch],
            device=self.torch_device,
            dtype=self.torch.float32,
        )
        dones = self.torch.tensor(
            [item["done"] for item in batch],
            device=self.torch_device,
            dtype=self.torch.float32,
        )
        return states, next_states, actions, rewards, dones

    def _train_from_replay(self) -> None:
        if len(self.replay_buffer) < self.batch_size:
            return
        if self.training_steps < self.warmup_steps:
            return

        batch_indices = self.rng.choice(
            len(self.replay_buffer),
            size=self.batch_size,
            replace=False,
        )
        batch = [self.replay_buffer[int(idx)] for idx in batch_indices]

        states, next_states, actions, rewards, dones = self._build_batch_tensors(batch)

        q_values = self.q_network(states).gather(1, actions.unsqueeze(1)).squeeze(1)
        with self.torch.no_grad():
            next_q_values = self.masked_max_q_values(
                self.target_network(next_states),
                [int(item["next_state"]) for item in batch],
            )
            targets = rewards + self.gamma * (1.0 - dones) * next_q_values

        loss = self.loss_fn(q_values, targets).mean()
        self.optimizer.zero_grad()
        loss.backward()
        self.clip_gradients()
        self.optimizer.step()
