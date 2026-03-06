"""
Environment correctness tests.

The gymnasium check_env() test is the primary correctness gate.
Additional sanity checks cover step count, observation shape, and
the baseline scoring engine's Haversine implementation.
"""
import math
import numpy as np
import pytest

from crowdless_ai.utils.haversine import distance_km
from crowdless_ai.env.crowdless_env import CrowdlessEnv, OBS_DIM, N_VENUES, N_STEPS


class TestHaversine:
    def test_same_point_is_zero(self):
        assert distance_km(37.9755, 23.7348, 37.9755, 23.7348) == pytest.approx(0.0, abs=1e-9)

    def test_syntagma_to_acropolis_approx(self):
        # Syntagma → Acropolis Museum coordinates are ~0.96 km apart
        d = distance_km(37.9755, 23.7348, 37.9684, 23.7285)
        assert 0.5 < d < 2.0

    def test_syntagma_to_glyfada_approx(self):
        # Syntagma → Glyfada Beach ~11 km
        d = distance_km(37.9755, 23.7348, 37.8735, 23.7327)
        assert 9.0 < d < 14.0

    def test_symmetry(self):
        d1 = distance_km(37.9755, 23.7348, 37.9684, 23.7285)
        d2 = distance_km(37.9684, 23.7285, 37.9755, 23.7348)
        assert d1 == pytest.approx(d2, rel=1e-6)


class TestCrowdlessEnv:
    def setup_method(self):
        self.env = CrowdlessEnv()

    def test_observation_space_shape(self):
        assert self.env.observation_space.shape == (OBS_DIM,)

    def test_action_space_shape(self):
        assert self.env.action_space.shape == (N_VENUES,)

    def test_action_space_bounds(self):
        assert self.env.action_space.low.min() == pytest.approx(0.0)
        assert self.env.action_space.high.max() == pytest.approx(50.0)

    def test_reset_returns_correct_shape(self):
        obs, info = self.env.reset(seed=0)
        assert obs.shape == (OBS_DIM,)
        assert isinstance(info, dict)

    def test_episode_terminates_after_n_steps(self):
        obs, _ = self.env.reset(seed=1)
        steps = 0
        while True:
            action = self.env.action_space.sample()
            obs, reward, terminated, truncated, info = self.env.step(action)
            steps += 1
            if terminated or truncated:
                break
        assert steps == N_STEPS

    def test_obs_in_observation_space(self):
        obs, _ = self.env.reset(seed=2)
        assert self.env.observation_space.contains(obs), (
            "Reset obs outside observation space"
        )
        action = self.env.action_space.sample()
        obs, *_ = self.env.step(action)
        assert self.env.observation_space.contains(obs), (
            "Step obs outside observation space"
        )

    def test_reward_is_scalar(self):
        self.env.reset(seed=3)
        action = np.zeros(N_VENUES, dtype=np.float32)
        _, reward, _, _, _ = self.env.step(action)
        assert isinstance(reward, float)

    def test_info_has_required_keys(self):
        self.env.reset(seed=4)
        _, _, _, _, info = self.env.step(np.zeros(N_VENUES, dtype=np.float32))
        for key in ("flash_crowd_count", "mean_satisfaction", "gini"):
            assert key in info, f"Missing info key: {key}"


def test_gymnasium_check_env():
    """Run the official gymnasium environment checker."""
    from gymnasium.utils.env_checker import check_env
    env = CrowdlessEnv()
    check_env(env, warn=True, skip_render_check=True)
