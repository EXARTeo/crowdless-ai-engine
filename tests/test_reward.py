"""
Unit tests for RewardCalculator.
"""
import numpy as np
import pytest

from crowdless_ai.reward.reward_calculator import RewardCalculator
from crowdless_ai.utils.metrics import gini_coefficient


class TestGini:
    def test_equal_distribution_is_zero(self):
        counts = np.ones(10)
        assert gini_coefficient(counts) == pytest.approx(0.0, abs=1e-6)

    def test_all_in_one_venue(self):
        counts = np.zeros(10)
        counts[0] = 100.0
        g = gini_coefficient(counts)
        # Perfect inequality: Gini approaches (n-1)/n
        assert g > 0.85

    def test_empty_is_zero(self):
        assert gini_coefficient(np.zeros(5)) == pytest.approx(0.0)


class TestRewardCalculator:
    def setup_method(self):
        self.calc = RewardCalculator()

    def test_perfect_scenario(self):
        # High satisfaction, no overcrowding, equal visits → positive reward
        user_scores = np.full(100, 80.0)
        live_occ = np.full(91, 30.0)  # well below 75%
        visit_counts = np.ones(91)

        reward, info = self.calc.compute(user_scores, live_occ, visit_counts)
        assert reward > 0
        assert info["crowding"] == pytest.approx(0.0)
        assert info["satisfaction"] == pytest.approx(0.80, abs=1e-6)

    def test_crowding_penalty_is_quadratic(self):
        # 95% occupancy: excess=20, penalty=20^2/900≈0.444
        live_occ = np.full(91, 95.0)
        user_scores = np.zeros(0)
        visit_counts = np.ones(91)

        _, info_95 = self.calc.compute(user_scores, live_occ, visit_counts)

        live_occ_76 = np.full(91, 76.0)
        _, info_76 = self.calc.compute(user_scores, live_occ_76, visit_counts)

        # 95% crowd penalty should be much larger than 76%
        assert info_95["crowding"] > info_76["crowding"] * 5

    def test_empty_users_gives_zero_satisfaction(self):
        user_scores = np.zeros(0)
        live_occ = np.zeros(91)
        visit_counts = np.zeros(91)
        _, info = self.calc.compute(user_scores, live_occ, visit_counts)
        assert info["satisfaction"] == pytest.approx(0.0)

    def test_reward_weights(self):
        # Verify R = 1.0*sat - 2.0*crowd - 0.5*fair
        user_scores = np.full(10, 50.0)
        live_occ = np.full(91, 80.0)  # excess=5, crowd=(5^2/900)*1
        visit_counts = np.array([100.0] + [0.0] * 90)

        reward, info = self.calc.compute(user_scores, live_occ, visit_counts)
        expected = (
            1.0 * info["satisfaction"]
            - 2.0 * info["crowding"]
            - 0.5 * info["fairness"]
        )
        assert reward == pytest.approx(expected, abs=1e-6)
