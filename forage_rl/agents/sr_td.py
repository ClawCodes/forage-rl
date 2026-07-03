"""SR-TD: Successor Representation learned via temporal difference updates."""

import numpy as np

from forage_rl.agents.base import BaseSuccessorAgent
from forage_rl.types import TimedTransition


class SRTDAgent(BaseSuccessorAgent):
    """
    SR-TD (Algorithm 1 in Russek et al. 2017).

    Learns the successor matrix M via TD updates applied directly to future
    state occupancy predictions. After each s → s' transition:

        M(s,:) += α_SR · (e_s + γ·M(s',:) − M(s,:))     [Eq 10]

    M only propagates via direct experience: it cannot infer that upstream
    states have changed without visiting them. This makes SR-TD capable of
    reward revaluation (latent learning) but not transition revaluation
    (detour / one-way corridor tasks).
    """

    def update_M(self, state: int, next_state: int) -> None:
        """TD update to row M(s,:) after observing transition s → s' (Eq 10)."""
        n = self.maze.observation_dim
        e_s = np.zeros(n)
        e_s[state] = 1.0
        self.M[state] += self.alpha_sr * (
            e_s + self.gamma * self.M[next_state] - self.M[state]
        )

    def _apply_update(self, t: TimedTransition) -> None:
        """Apply all updates for a single observed transition."""
        self.update_r(t.state, t.action, t.reward, t.time_spent)
        self.update_M(t.state, t.next_state)
        self.update_w(t.state, t.reward)
        self.update_q_cache()
