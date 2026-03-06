"""
Head-to-head comparison: Baseline (no AI) vs. AI agent.

Runs N episodes with each policy and reports:
  - Flash crowd events (venues hitting ≥80% occupancy)
  - Mean user satisfaction
  - Gini coefficient of visit distribution
  - Top-5 venue concentration
"""
from __future__ import annotations

import numpy as np

from crowdless_ai.env.crowdless_env import CrowdlessEnv, N_VENUES
from crowdless_ai.utils.metrics import flash_crowd_count, gini_coefficient, top_k_concentration


def _run_episode_baseline(env: CrowdlessEnv, seed: int) -> dict:
    """Run one episode with zero penalties (pure baseline scoring)."""
    obs, _ = env.reset(seed=seed)
    total_flash = 0
    total_sat = 0.0
    all_visits = np.zeros(N_VENUES, dtype=np.float32)
    step_count = 0

    while True:
        zero_action = np.zeros(N_VENUES, dtype=np.float32)
        obs, reward, terminated, truncated, info = env.step(zero_action)
        total_flash += info["flash_crowd_count"]
        total_sat += info["satisfaction"]
        all_visits += env._state.visit_counts
        step_count += 1
        if terminated or truncated:
            break

    return {
        "flash_crowd_events": total_flash,
        "mean_satisfaction": total_sat / max(step_count, 1),
        "gini": gini_coefficient(all_visits),
        "top5_concentration": top_k_concentration(all_visits, k=5),
    }


def _run_episode_ai(env: CrowdlessEnv, agent, seed: int) -> dict:
    """Run one episode with the trained agent's policy."""
    obs, _ = env.reset(seed=seed)
    total_flash = 0
    total_sat = 0.0
    all_visits = np.zeros(N_VENUES, dtype=np.float32)
    step_count = 0

    while True:
        action, _ = agent.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(action)
        total_flash += info["flash_crowd_count"]
        total_sat += info["satisfaction"]
        all_visits += env._state.visit_counts
        step_count += 1
        if terminated or truncated:
            break

    return {
        "flash_crowd_events": total_flash,
        "mean_satisfaction": total_sat / max(step_count, 1),
        "gini": gini_coefficient(all_visits),
        "top5_concentration": top_k_concentration(all_visits, k=5),
    }


def run_comparison(
    agent,
    n_episodes: int = 10,
    seed_start: int = 0,
) -> dict:
    """
    Run n_episodes each for baseline and AI, return aggregated metrics.

    Parameters
    ----------
    agent       : trained SB3 PPO model (or None for baseline-only run)
    n_episodes  : number of episodes per policy
    seed_start  : starting seed for reproducibility
    """
    env = CrowdlessEnv()

    baseline_results = []
    ai_results = []

    for ep in range(n_episodes):
        seed = seed_start + ep
        baseline_results.append(_run_episode_baseline(env, seed))
        if agent is not None:
            ai_results.append(_run_episode_ai(env, agent, seed))

    def _agg(results: list[dict]) -> dict:
        keys = results[0].keys()
        return {k: float(np.mean([r[k] for r in results])) for k in keys}

    summary = {
        "baseline": _agg(baseline_results),
        "ai": _agg(ai_results) if ai_results else {},
    }

    return summary


def print_comparison_table(summary: dict) -> None:
    baseline = summary["baseline"]
    ai = summary.get("ai", {})

    metrics = [
        ("Flash crowd events / ep", "flash_crowd_events", ".1f"),
        ("Mean user satisfaction",  "mean_satisfaction",  ".3f"),
        ("Gini coefficient",        "gini",               ".3f"),
        ("Top-5 concentration",     "top5_concentration", ".3f"),
    ]

    header = f"{'Metric':<30} {'Baseline':>12} {'AI Agent':>12} {'Delta %':>10}"
    print(header)
    print("-" * len(header))

    for label, key, fmt in metrics:
        b_val = baseline.get(key, float("nan"))
        a_val = ai.get(key, float("nan")) if ai else float("nan")
        if b_val != 0:
            delta = (a_val - b_val) / abs(b_val) * 100
        else:
            delta = float("nan")
        fmt_str = f"{{:{fmt}}}"
        print(
            f"{label:<30} "
            f"{fmt_str.format(b_val):>12} "
            f"{fmt_str.format(a_val) if ai else 'N/A':>12} "
            f"{delta:>+9.1f}%" if not (ai and key not in ai) else
            f"{label:<30} {fmt_str.format(b_val):>12} {'N/A':>12} {'N/A':>10}"
        )
