"""Time-aware Q-learning agent."""

from forage_rl.config import DefaultParams
from forage_rl.environments import Maze
from forage_rl.types import TimedTransition

from .base import BaseTimedTabularAgent
from .base.dwell_time import next_time_spent
from .q_table import QTable


class QLearningTime(BaseTimedTabularAgent):
    """
    Q-learning agent with time-aware state representation. (i.e. Q(s, t, a))

    Uses Boltzmann exploration and incorporates time spent in state.
    """

    def __init__(
        self,
        maze: Maze,
        num_episodes: int = DefaultParams.TRAINING_EPISODES,
        alpha: float = DefaultParams.ALPHA,
        gamma: float = DefaultParams.GAMMA,
        beta: float = DefaultParams.BETA,
        seed: int | None = None,
    ):
        super().__init__(maze, q_table=QTable(maze, timed=True), beta=beta, seed=seed)
        self.num_episodes = num_episodes
        self.alpha = alpha
        self.gamma = gamma

    def update_q_value(self, t: TimedTransition):
        """Update Q-value using TD learning."""
        updated_time_spent = next_time_spent(
            t.state,
            t.next_state,
            t.time_spent,
            horizon=self.maze.horizon,
        )
        td_target = t.reward + self.gamma * self.q_table.max_value(
            t.next_state, updated_time_spent
        )
        td_error = td_target - self.q_table.get(t.state, t.action, t.time_spent)
        self.q_table.update(t.state, t.action, self.alpha * td_error, t.time_spent)

    def _apply_update(self, t: TimedTransition) -> None:
        """Apply the TD update for one observed transition."""
        self.update_q_value(t)
