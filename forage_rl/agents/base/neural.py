"""Shared neural-agent infrastructure for DQN-style agents."""

from __future__ import annotations

from abc import abstractmethod
from collections import deque
from collections.abc import Mapping
import json
from pathlib import Path
from typing import Any, Final, TypedDict

import numpy as np

from forage_rl.agents.context import (
    DEFAULT_NEURAL_CONTEXT_MODE,
    NeuralContextMode,
    context_mode_feature_dim,
    context_mode_feature_components,
    validate_context_mode,
)
from forage_rl.config import DefaultParams
from forage_rl.environments import Maze
from forage_rl.types import RunDataset, TimedTransition, Trajectory
from forage_rl.utils.torch_support import require_torch
from forage_rl.utils.validation import (
    require_float_range,
    require_non_negative_int,
    require_positive_float,
    require_positive_int,
)

from .core import BaseAgent
from .dwell_time import next_time_spent


NEURAL_INIT_MODES: Final[tuple[str, ...]] = ("fresh", "pretrained")
_CHECKPOINT_REQUIRED_KEYS: Final[tuple[str, ...]] = (
    "model_state_dict",
    "target_model_state_dict",
    "optimizer_state_dict",
    "feature_schema_version",
    "feature_dim",
    "feature_components",
    "context_mode",
)
_CHECKPOINT_STATE_DICT_KEYS: Final[tuple[str, ...]] = (
    "model_state_dict",
    "target_model_state_dict",
    "optimizer_state_dict",
)


def validate_neural_init_mode(init_mode: str) -> str:
    """Return a supported neural initialization mode or raise ValueError."""
    if init_mode not in NEURAL_INIT_MODES:
        raise ValueError(
            f"init_mode must be one of {NEURAL_INIT_MODES}, got {init_mode!r}."
        )
    return init_mode


class NeuralContext(TypedDict):
    prev_action: int | None
    prev_reward: float


class BaseNeuralAgent(BaseAgent):
    """Shared PyTorch-backed Q-learning infrastructure.

    Subclasses provide the network architecture through ``_build_model`` and
    the model-specific forward pass through ``_predict_q_values``. This base
    class owns the common neural-agent contract: feature-schema construction,
    CPU-only Torch setup, online/target network initialization, Boltzmann action
    masking, gradient clipping, and checkpoint compatibility checks.
    """

    agent_name: str
    # Populated by each concrete subclass' __init__; used by the shared driver.
    replay_buffer: deque

    def __init__(
        self,
        maze: "Maze",
        *,
        num_episodes: int = DefaultParams.TRAINING_EPISODES,
        gamma: float = DefaultParams.GAMMA,
        beta: float = DefaultParams.BETA,
        learning_rate: float = DefaultParams.NEURAL_LEARNING_RATE,
        batch_size: int = DefaultParams.BATCH_SIZE,
        replay_capacity: int = DefaultParams.REPLAY_CAPACITY,
        target_update_interval: int = DefaultParams.TARGET_UPDATE_INTERVAL,
        gradient_clip: float = DefaultParams.GRADIENT_CLIP,
        init_mode: str = "fresh",
        checkpoint_path: Path | str | None = None,
        context_mode: NeuralContextMode = DEFAULT_NEURAL_CONTEXT_MODE,
        seed: int | None = None,
    ):
        """Initialize shared state for DQN-style agents.

        Training parameters:
            ``num_episodes`` controls how many episodes ``train`` should run,
            ``gamma`` is the TD discount, ``learning_rate`` configures Adam,
            ``batch_size`` and ``replay_capacity`` configure replay, and
            ``target_update_interval`` controls target-network sync cadence.

        Stabilization parameters:
            ``gradient_clip`` is the maximum gradient norm applied after each
            backward pass. ``beta`` is inherited from ``BaseAgent`` and controls
            Boltzmann action-selection sharpness.

        Checkpoint parameters:
            ``init_mode="fresh"`` starts from newly initialized networks.
            ``init_mode="pretrained"`` loads either the canonical checkpoint for
            the maze/agent/context or the explicit ``checkpoint_path``.

        Input-schema parameters:
            ``context_mode`` selects which non-observation features are appended
            to the one-hot state input. ``seed`` seeds both the NumPy policy RNG
            in ``BaseAgent`` and Torch weight initialization.
        """
        super().__init__(maze, beta=beta, seed=seed)
        resolved_learning_rate = float(learning_rate)
        require_non_negative_int("num_episodes", num_episodes)
        require_float_range(
            "gamma",
            gamma,
            minimum=0.0,
            maximum=1.0,
            include_minimum=False,
        )
        resolved_gamma = float(gamma)
        require_positive_float("learning_rate", resolved_learning_rate)
        require_positive_int("batch_size", batch_size)
        require_positive_int("replay_capacity", replay_capacity)
        require_positive_int("target_update_interval", target_update_interval)
        require_positive_float("gradient_clip", gradient_clip)
        self.num_episodes = num_episodes
        self.gamma = resolved_gamma
        self.learning_rate = resolved_learning_rate
        self.batch_size = batch_size
        self.replay_capacity = replay_capacity
        self.target_update_interval = target_update_interval
        self.gradient_clip = gradient_clip
        self.init_mode = validate_neural_init_mode(init_mode)
        self.context_mode = validate_context_mode(context_mode)
        self.device = "cpu"
        self.obs_dim = int(getattr(maze.observation_space, "n"))
        self._valid_actions_by_state = tuple(
            tuple(self.maze.valid_actions(state_idx))
            for state_idx in range(self.obs_dim)
        )
        self.feature_schema_version = DefaultParams.NEURAL_INPUT_SCHEMA_VERSION
        self.feature_schema_components = context_mode_feature_components(
            self.context_mode
        )
        action_dim = int(self.maze.num_actions)
        self.feature_dim = context_mode_feature_dim(
            self.context_mode,
            observation_dim=self.obs_dim,
            action_dim=action_dim,
        )
        self.training_steps = 0

        self.torch = require_torch()
        self.nn = self.torch.nn
        self.optim = self.torch.optim
        self.torch_device = self.torch.device("cpu")
        self.loss_fn = self.nn.SmoothL1Loss(reduction="none")

        torch_seed = DefaultParams.DEFAULT_SEED if seed is None else seed
        self.torch.manual_seed(torch_seed)

        self.q_network = self._build_model().to(self.torch_device)
        self.target_network = self._build_model().to(self.torch_device)
        self.optimizer = self.optim.Adam(
            self.q_network.parameters(),
            lr=self.learning_rate,
        )
        self.sync_target_network()

        if self.init_mode == "pretrained":
            self.load_pretrained_checkpoint(checkpoint_path)

    @abstractmethod
    def _build_model(self) -> Any:
        """Build the online or target network."""

    def _default_checkpoint_path(self) -> Path:
        from forage_rl.agents.registry import Agent
        from forage_rl.utils.io import resolve_checkpoint_load_path

        maze_name = self.maze.maze_spec.maze.name
        observable = self.maze.observable
        return resolve_checkpoint_load_path(
            Agent(self.agent_name),
            maze_name,
            observable,
            context_mode=self.context_mode,
            horizon=self.maze.horizon,
        )

    def load_pretrained_checkpoint(self, path: Path | str | None = None) -> None:
        """Load an explicit checkpoint or the canonical checkpoint for this agent."""
        resolved_path = self._default_checkpoint_path() if path is None else Path(path)
        self.load_checkpoint(resolved_path, requires_metadata=path is None)

    def _validate_checkpoint_horizon_metadata(
        self,
        path: Path,
        *,
        requires_metadata: bool,
    ) -> None:
        """Reject pretrained checkpoints whose saved horizon differs from this maze."""
        metadata_path = path.with_suffix(".json")
        if not metadata_path.exists():
            if requires_metadata:
                raise ValueError(
                    f"Checkpoint metadata is missing for {path.name}; regenerate pretrained "
                    "neural checkpoints with the current code."
                )
            return

        try:
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ValueError(
                f"Checkpoint metadata at {metadata_path} is not valid JSON."
            ) from exc
        if not isinstance(metadata, Mapping):
            raise ValueError(
                f"Checkpoint metadata at {metadata_path} must contain a mapping."
            )
        if "horizon" not in metadata:
            raise ValueError(
                f"Checkpoint metadata at {metadata_path} is missing horizon and must be "
                "regenerated."
            )

        try:
            checkpoint_horizon = int(metadata["horizon"])
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"Checkpoint metadata at {metadata_path} has invalid horizon "
                f"{metadata['horizon']!r}."
            ) from exc
        if checkpoint_horizon != self.maze.horizon:
            raise ValueError(
                f"Checkpoint metadata at {metadata_path} uses horizon={checkpoint_horizon}, "
                f"but this agent expects horizon={self.maze.horizon}."
            )

    def _encode_prev_action(self, prev_action: int | None) -> np.ndarray:
        """Encode the previous action as a one-hot vector or zeros at episode start."""
        action_feature = np.zeros(self.maze.num_actions, dtype=np.float32)
        if prev_action is None:
            return action_feature
        action_feature[int(prev_action)] = 1.0
        return action_feature

    def encode_feature_array(
        self,
        state: int,
        time_spent: int,
        prev_action: int | None = None,
        prev_reward: float = 0.0,
    ) -> np.ndarray:
        """Encode the full neural-agent context into a feature array."""
        feature_parts: list[np.ndarray] = []
        observation_feature = np.zeros(self.obs_dim, dtype=np.float32)
        observation_feature[int(state)] = 1.0
        feature_parts.append(observation_feature)

        horizon = max(self.maze.horizon - 1, 1)
        if "normalized_time_spent" in self.feature_schema_components:
            feature_parts.append(
                np.array(
                    [float(min(time_spent, self.maze.horizon - 1)) / float(horizon)],
                    dtype=np.float32,
                )
            )
        if "prev_reward" in self.feature_schema_components:
            feature_parts.append(np.array([float(prev_reward)], dtype=np.float32))
        if "prev_action_one_hot" in self.feature_schema_components:
            feature_parts.append(self._encode_prev_action(prev_action))
        return np.concatenate(feature_parts, dtype=np.float32)

    def encode_feature_tensor(
        self,
        state: int,
        time_spent: int,
        prev_action: int | None = None,
        prev_reward: float = 0.0,
    ):
        """Encode an observation and context into a network input tensor."""
        feature = self.encode_feature_array(
            state,
            time_spent,
            prev_action=prev_action,
            prev_reward=prev_reward,
        )
        return self.torch.tensor(feature, device=self.torch_device)

    def initial_context(self) -> NeuralContext:
        """Return the deterministic episode-start context."""
        return {"prev_action": None, "prev_reward": 0.0}

    def next_context(self, action: int, reward: float) -> NeuralContext:
        """Return the context that should be used on the next decision step."""
        return {"prev_action": int(action), "prev_reward": float(reward)}

    def feature_schema_metadata(self) -> dict[str, object]:
        """Return metadata describing the current neural input schema."""
        return {
            "feature_schema_version": int(self.feature_schema_version),
            "feature_dim": int(self.feature_dim),
            "feature_components": list(self.feature_schema_components),
            "context_mode": self.context_mode.value,
        }

    def sync_target_network(self) -> None:
        """Copy online-network weights into the target network."""
        self.target_network.load_state_dict(self.q_network.state_dict())

    def maybe_sync_target_network(self) -> None:
        """Update the target network on the configured cadence."""
        if self.training_steps % self.target_update_interval == 0:
            self.sync_target_network()

    def clip_gradients(self) -> None:
        """Apply gradient clipping when training neural agents."""
        self.nn.utils.clip_grad_norm_(self.q_network.parameters(), self.gradient_clip)

    def q_values_for_feature(self, feature, hidden: Any = None):
        """Run the online network on a single feature vector."""
        with self.torch.no_grad():
            return self._predict_q_values(self.q_network, feature, hidden)

    def valid_actions(self, state: int) -> tuple[int, ...]:
        """Return cached valid global actions for an encoded state/observation."""
        return self._valid_actions_by_state[int(state)]

    def action_probabilities_for_state(self, q_values, state: int) -> np.ndarray:
        """Return Boltzmann action probabilities with invalid actions masked out."""
        q_numpy = q_values.detach().cpu().numpy()
        valid_actions = np.asarray(self.valid_actions(state), dtype=int)
        valid_probs = self.boltzmann_action_probs(q_numpy[valid_actions])
        action_probs = np.zeros_like(q_numpy, dtype=float)
        action_probs[valid_actions] = valid_probs
        return action_probs

    def masked_max_q_values(self, q_values, states) -> Any:
        """Return max-Q values after excluding actions invalid in each state."""
        masked_q_values = q_values.clone()
        flat_q_values = masked_q_values.reshape(-1, masked_q_values.shape[-1])
        flat_states = np.asarray(states, dtype=int).reshape(-1)
        invalid_fill_value = self.torch.finfo(masked_q_values.dtype).min

        for row_index, state_idx in enumerate(flat_states):
            valid_actions = self.valid_actions(int(state_idx))
            valid_mask = self.torch.zeros(
                flat_q_values.shape[-1],
                dtype=self.torch.bool,
                device=flat_q_values.device,
            )
            valid_mask[list(valid_actions)] = True
            flat_q_values[row_index, ~valid_mask] = invalid_fill_value

        return masked_q_values.max(dim=-1).values

    @abstractmethod
    def _predict_q_values(self, model, feature, hidden: Any = None):
        """Return q-values (and optional hidden state) for a single feature vector."""

    def action_from_q_values(self, q_values, state: int) -> tuple[int, float]:
        """Sample an action and return its log-probability under Boltzmann policy."""
        action_probs = self.action_probabilities_for_state(q_values, state)
        action = int(self.rng.choice(len(action_probs), p=action_probs))
        return action, float(np.log(action_probs[action]))

    # --- Shared rollout driver -------------------------------------------------
    #
    # DQN and the recurrent agents run the same online loop: pick an action from
    # the current policy, step the maze, store the step, and learn from replay.
    # Subclasses supply only what differs: how the network maps a feature to
    # q-values (``_policy_q_values``, which also advances any recurrent hidden
    # state), how a step is buffered (``_store_step``), how a gradient update is
    # taken (``_train_from_replay``), and any per-episode reset/finalize.

    @abstractmethod
    def _policy_q_values(self, feature):
        """Return q-values for one feature, advancing recurrent hidden state."""

    @abstractmethod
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
        """Append one observed step to this agent's replay buffer."""

    @abstractmethod
    def _train_from_replay(self) -> None:
        """Take one gradient step from sampled replay, if enough data exists."""

    def _begin_episode(self) -> None:
        """Reset per-episode policy state. Default: no-op."""

    def _end_episode(self) -> None:
        """Finalize per-episode replay state. Default: no-op."""

    def _learn_from_step(self) -> None:
        """Advance the step counter, replay-train, and sync the target network."""
        self.training_steps += 1
        self._train_from_replay()
        self.maybe_sync_target_network()

    def choose_action(
        self,
        state: int,
        time_spent: int,
        prev_action: int | None = None,
        prev_reward: float = 0.0,
    ) -> int:
        """Choose an action from the current network policy."""
        feature = self.encode_feature_tensor(
            state,
            time_spent,
            prev_action=prev_action,
            prev_reward=prev_reward,
        )
        q_values = self._policy_q_values(feature)
        action, _ = self.action_from_q_values(q_values, state)
        return action

    def train(self, verbose: bool = True) -> RunDataset:
        """Train the agent and return one run dataset."""
        trajectories: list[Trajectory[TimedTransition]] = []

        for episode_idx in range(self.num_episodes):
            state, _ = self.maze.reset()
            time_spent = 0
            context = self.initial_context()
            done = False
            episode_transitions: list[TimedTransition] = []
            self._begin_episode()

            while not done:
                action = self.choose_action(
                    state,
                    time_spent,
                    prev_action=context["prev_action"],
                    prev_reward=context["prev_reward"],
                )
                transition, done = self.maze.step_transition(action)
                timed_transition = TimedTransition.from_transition(
                    transition,
                    time_spent,
                )
                episode_transitions.append(timed_transition)

                updated_time_spent = next_time_spent(
                    state,
                    timed_transition.next_state,
                    time_spent,
                    horizon=self.maze.horizon,
                )
                self._store_step(
                    timed_transition.state,
                    time_spent,
                    context["prev_action"],
                    context["prev_reward"],
                    timed_transition.action,
                    timed_transition.reward,
                    timed_transition.next_state,
                    updated_time_spent,
                    done,
                )
                self._learn_from_step()

                state = timed_transition.next_state
                time_spent = updated_time_spent
                context = self.next_context(
                    timed_transition.action,
                    timed_transition.reward,
                )

            self._end_episode()
            trajectories.append(Trajectory(transitions=episode_transitions))
            if verbose and episode_idx % 100 == 0:
                print(f"Episode {episode_idx}, replay={len(self.replay_buffer)}")

        return RunDataset(trajectories=trajectories)

    def simulate(self, trajectory: Trajectory) -> list[float]:
        """Evaluate one episode while preserving online learning semantics.

        This mutates replay and optimizer state so repeated calls behave like a
        continuing evaluator rather than a pure forward pass.
        """
        log_likelihoods: list[float] = []
        self._begin_episode()
        context = self.initial_context()

        transitions = trajectory.transitions
        for step_index, transition in enumerate(transitions):
            time_spent = getattr(transition, "time_spent", 0)
            feature = self.encode_feature_tensor(
                transition.state,
                time_spent,
                prev_action=context["prev_action"],
                prev_reward=context["prev_reward"],
            )
            q_values = self._policy_q_values(feature)
            action_probs = self.action_probabilities_for_state(
                q_values,
                transition.state,
            )
            log_likelihoods.append(float(np.log(action_probs[transition.action])))

            updated_time_spent = next_time_spent(
                transition.state,
                transition.next_state,
                time_spent,
                horizon=self.maze.horizon,
            )
            self._store_step(
                transition.state,
                time_spent,
                context["prev_action"],
                context["prev_reward"],
                transition.action,
                transition.reward,
                transition.next_state,
                updated_time_spent,
                step_index == len(transitions) - 1,
            )
            self._learn_from_step()
            context = self.next_context(transition.action, transition.reward)

        self._end_episode()
        return log_likelihoods

    def _require_checkpoint_file(self, path: Path | str) -> Path:
        checkpoint_path = Path(path)
        if not checkpoint_path.exists():
            raise FileNotFoundError(
                f"Checkpoint file does not exist: {checkpoint_path}"
            )
        if not checkpoint_path.is_file():
            raise ValueError(
                f"Checkpoint path must point to a file, got {checkpoint_path}."
            )
        return checkpoint_path

    def _load_checkpoint_payload(
        self,
        checkpoint_path: Path,
    ) -> Mapping[str, Any]:
        try:
            checkpoint = self.torch.load(
                checkpoint_path,
                map_location=self.torch_device,
                weights_only=False,
            )
        except Exception as exc:
            raise ValueError(
                f"Could not load checkpoint at {checkpoint_path}."
            ) from exc

        if not isinstance(checkpoint, Mapping):
            raise ValueError(
                f"Checkpoint at {checkpoint_path} must contain a mapping, "
                f"got {type(checkpoint).__name__}."
            )

        return checkpoint

    def _validate_checkpoint_required_keys(
        self,
        checkpoint_path: Path,
        checkpoint: Mapping[str, Any],
    ) -> None:
        missing_keys = [
            key for key in _CHECKPOINT_REQUIRED_KEYS if key not in checkpoint
        ]
        if missing_keys:
            missing = ", ".join(missing_keys)
            raise ValueError(
                f"Checkpoint at {checkpoint_path} is missing required key(s): {missing}."
            )

    def _validate_checkpoint_state_dicts(
        self,
        checkpoint_path: Path,
        checkpoint: Mapping[str, Any],
    ) -> None:
        for key in _CHECKPOINT_STATE_DICT_KEYS:
            if not isinstance(checkpoint[key], Mapping):
                raise ValueError(
                    f"Checkpoint at {checkpoint_path} has invalid {key}; "
                    "expected a state-dict mapping."
                )

    def _checkpoint_schema_values(
        self,
        checkpoint_path: Path,
        checkpoint: Mapping[str, Any],
    ) -> tuple[int, int, list[Any], NeuralContextMode]:
        try:
            schema_version = int(checkpoint["feature_schema_version"])
            feature_dim = int(checkpoint["feature_dim"])
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"Checkpoint at {checkpoint_path} has invalid feature schema metadata."
            ) from exc

        try:
            checkpoint_context_mode = validate_context_mode(checkpoint["context_mode"])
        except ValueError as exc:
            raise ValueError(
                f"Checkpoint at {checkpoint_path} has invalid context_mode "
                f"{checkpoint['context_mode']!r}."
            ) from exc

        try:
            feature_components = list(checkpoint["feature_components"])
        except TypeError as exc:
            raise ValueError(
                f"Checkpoint at {checkpoint_path} has invalid feature_components."
            ) from exc
        return schema_version, feature_dim, feature_components, checkpoint_context_mode

    def _validate_checkpoint_schema(
        self,
        checkpoint_path: Path,
        checkpoint: Mapping[str, Any],
    ) -> None:
        (
            schema_version,
            feature_dim,
            feature_components,
            checkpoint_context_mode,
        ) = self._checkpoint_schema_values(checkpoint_path, checkpoint)

        if (
            schema_version != self.feature_schema_version
            or feature_dim != self.feature_dim
            or list(feature_components) != list(self.feature_schema_components)
            or checkpoint_context_mode != self.context_mode
        ):
            raise ValueError(
                f"Checkpoint at {checkpoint_path} uses neural feature schema "
                f"(version={schema_version}, feature_dim={feature_dim}, "
                f"components={feature_components}, context_mode={checkpoint_context_mode}) "
                f"but this agent expects "
                f"{self.feature_schema_metadata()}. Retrain pretrained neural "
                "checkpoints with the current code."
            )

    def _validate_checkpoint_payload(
        self,
        checkpoint_path: Path,
        checkpoint: Mapping[str, Any],
    ) -> None:
        self._validate_checkpoint_required_keys(checkpoint_path, checkpoint)
        self._validate_checkpoint_state_dicts(checkpoint_path, checkpoint)
        self._validate_checkpoint_schema(checkpoint_path, checkpoint)

    def _load_checkpoint_state(self, checkpoint: Mapping[str, Any]) -> None:
        self.q_network.load_state_dict(checkpoint["model_state_dict"])
        self.target_network.load_state_dict(checkpoint["target_model_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        self.training_steps = int(checkpoint.get("training_steps", 0))

    def load_checkpoint(
        self,
        path: Path | str,
        *,
        requires_metadata: bool = False,
    ) -> None:
        """Load a checkpoint into the online and target networks."""
        checkpoint_path = self._require_checkpoint_file(path)
        self._validate_checkpoint_horizon_metadata(
            checkpoint_path,
            requires_metadata=requires_metadata,
        )
        checkpoint = self._load_checkpoint_payload(checkpoint_path)
        self._validate_checkpoint_payload(checkpoint_path, checkpoint)
        self._load_checkpoint_state(checkpoint)

    def save_checkpoint(self, path: Path) -> None:
        """Persist online-network training state for warm-started evaluators."""
        path.parent.mkdir(parents=True, exist_ok=True)
        self.torch.save(
            {
                "model_state_dict": self.q_network.state_dict(),
                "target_model_state_dict": self.target_network.state_dict(),
                "optimizer_state_dict": self.optimizer.state_dict(),
                "training_steps": self.training_steps,
                **self.feature_schema_metadata(),
            },
            path,
        )
