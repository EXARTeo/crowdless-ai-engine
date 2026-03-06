"""
Isolated, unit-testable reward function for the Crowdless PPO agent.

R = 1.0 * R_satisfaction - 2.0 * R_crowding - 0.5 * R_fairness

R_satisfaction = mean(user_score_received / 100)
R_crowding     = mean(max(0, occ[i] - 75)^2 / 900)  for all venues
R_fairness     = Gini(venue_visit_counts)
"""
from __future__ import annotations

import numpy as np

from crowdless_ai.utils.metrics import gini_coefficient


class RewardCalculator:
    W_SAT = 1.0
    W_CROWD = 2.0
    W_FAIR = 0.5

    def compute(
        self,
        user_scores: np.ndarray,       # shape (N,) — raw scores 0..100
        live_occupancy: np.ndarray,    # shape (91,) — current % occupancy
        visit_counts: np.ndarray,      # shape (91,) — visits this step
    ) -> tuple[float, dict]:
        """
        Compute the scalar reward and a breakdown dict.

        Returns
        -------
        reward : float
        info   : dict with keys 'satisfaction', 'crowding', 'fairness'
        """
        if len(user_scores) == 0:
            r_sat = 0.0
        else:
            r_sat = float(np.mean(user_scores)) / 100.0

        # Quadratic penalty — 95% occ → (20^2)/900 ≈ 0.44; 76% → (1^2)/900 ≈ 0.001
        excess = np.maximum(0.0, live_occupancy - 75.0)
        r_crowd = float(np.mean(excess ** 2 / 900.0))

        r_fair = gini_coefficient(visit_counts)

        reward = (
            self.W_SAT * r_sat
            - self.W_CROWD * r_crowd
            - self.W_FAIR * r_fair
        )

        info = {
            "satisfaction": r_sat,
            "crowding": r_crowd,
            "fairness": r_fair,
        }
        return reward, info
