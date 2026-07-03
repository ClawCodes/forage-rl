"""Model-based reinforcement learning agent."""

from forage_rl.config import DefaultParams
from forage_rl.environments import Maze
from forage_rl.types import TimedTransition

from .base import BaseTimedTabularAgent
from .base.reward import update_running_average
from .q_table import QTable


class MBRL(BaseTimedTabularAgent):
    """
    Model-based RL using value iteration with known dynamics and learned rewards.

    The agent learns the reward function through experience while assuming
    the transition dynamics are known. After each observation, it performs
    value iteration to update its Q-values.
    """

    def __init__(
        self,
        maze: Maze,
        num_episodes: int = DefaultParams.TRAINING_EPISODES,
        gamma: float = DefaultParams.GAMMA,
        num_planning_steps: int = DefaultParams.NUM_PLANNING_STEPS,
        beta: float = DefaultParams.BETA,
        seed: int | None = None,
    ):
        super().__init__(maze, q_table=QTable(maze, timed=True), beta=beta, seed=seed)
        self.num_episodes = num_episodes
        self.gamma = gamma
        self.num_planning_steps = num_planning_steps
        self.r_table = QTable(maze, timed=True)
        self.count = QTable(maze, timed=True)

    def q_value_iteration(self):
        """Perform Q-value iteration using learned rewards and known transitions."""
        get_transitions = (
            self.maze.obs_transition_distribution
            if not self.maze.observable
            else self.maze.transition_distribution
        )
        for _ in range(self.num_planning_steps):
            for s in range(self.maze.observation_dim):
                for t in range(self.maze.horizon):
                    for a in self.q_table.valid_actions(s):
                        r_sa = self.r_table.get(s, a, t)
                        next_q = sum(
                            prob
                            * self.q_table.max_value(
                                ns,
                                min(t + 1, self.maze.horizon - 1) if ns == s else 0,
                            )
                            for ns, prob in get_transitions(s, a)
                        )
                        self.q_table.set(s, a, r_sa + self.gamma * next_q, t)

    def _apply_update(self, t: TimedTransition) -> None:
        """Update the learned reward estimate, then replan with value iteration."""
        update_running_average(
            self.r_table,
            self.count,
            t.state,
            t.action,
            t.reward,
            t.time_spent,
        )
        self.q_value_iteration()
