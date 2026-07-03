"""Time-aware tabular rollout driver shared by Boltzmann tabular agents."""

from abc import abstractmethod

import numpy as np

from forage_rl.types import RunDataset, TimedTransition, Trajectory

from .dwell_time import next_time_spent
from .tabular import BaseTabularAgent


class BaseTimedTabularAgent(BaseTabularAgent):
    """Tabular agents that roll out a time-aware Boltzmann policy over TimedTransitions.

    Every timed tabular agent shares one rollout: choose an action from the
    per-(state, time) action values, step the maze, record the transition, apply
    the agent's learning rule, and advance. ``simulate`` replays a trajectory
    under the same policy, accumulating one log-likelihood per transition.

    Subclasses supply only what differs:

    - ``_apply_update`` (required): the per-transition learning rule.
    - ``_policy_values`` (optional): the action-value source; defaults to the
      timed Q-table row, overridden by agents with a different value function.
    - ``_begin_episode`` (optional): reset per-episode cross-step state.
    """

    log_every: int = 50

    # Set by every concrete subclass' __init__; declared here for the shared driver.
    num_episodes: int

    def _policy_values(self, state: int, time_spent: int) -> np.ndarray:
        """Return action values over the valid local actions at (state, time_spent)."""
        return self.q_table.action_values(state, time_spent)

    @abstractmethod
    def _apply_update(self, t: TimedTransition) -> None:
        """Apply this agent's learning rule for one observed transition."""
        ...

    def _begin_episode(self) -> None:
        """Reset per-episode cross-step state. Default: no-op."""

    def train(self, verbose: bool = True) -> RunDataset:
        """Train the agent and return one trajectory per episode."""
        trajectories: list[Trajectory[TimedTransition]] = []

        for episode in range(self.num_episodes):
            state, _ = self.maze.reset()
            time_spent = 0
            done = False
            self._begin_episode()
            episode_transitions: list[TimedTransition] = []

            while not done:
                local_idx = self.choose_action_boltzmann(
                    self._policy_values(state, time_spent)
                )
                action = self.q_table.local_to_global(state, local_idx)
                transition, done = self.maze.step_transition(action)
                timed_t = TimedTransition.from_transition(transition, time_spent)
                episode_transitions.append(timed_t)
                self._apply_update(timed_t)
                time_spent = next_time_spent(
                    state,
                    timed_t.next_state,
                    time_spent,
                    horizon=self.maze.horizon,
                )
                state = timed_t.next_state

            trajectories.append(Trajectory(transitions=episode_transitions))
            if verbose and episode % self.log_every == 0:
                print(f"Episode {episode}")

        if verbose:
            print("Training completed.")
            self.print_policy()

        return RunDataset(trajectories=trajectories)

    def simulate(self, trajectory: Trajectory) -> list[float]:
        """Return per-transition log-likelihoods while updating internal state."""
        log_likelihoods: list[float] = []
        self._begin_episode()

        for t in trajectory.transitions:
            time_spent = getattr(t, "time_spent", None)
            if time_spent is None:
                raise ValueError(
                    "simulate requires timed transitions with a time_spent field."
                )
            action_probs = self.boltzmann_action_probs(
                self._policy_values(t.state, time_spent)
            )
            local_idx = self.q_table.global_to_local(t.state, t.action)
            log_likelihoods.append(float(np.log(action_probs[local_idx])))
            self._apply_update(t)

        return log_likelihoods
