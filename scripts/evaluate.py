"""
Load a trained checkpoint and run evaluation episodes.

Usage:
  python scripts/evaluate.py --model models/final/ppo_crowdless_final.zip
  python scripts/evaluate.py --model models/final/best_model.zip --episodes 20
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
from stable_baselines3 import PPO

from crowdless_ai.env.crowdless_env import CrowdlessEnv, N_VENUES
from crowdless_ai.utils.metrics import gini_coefficient, flash_crowd_count, top_k_concentration


def run_eval_episode(model: PPO, env: CrowdlessEnv, seed: int) -> dict:
    obs, _ = env.reset(seed=seed)
    ep_reward = 0.0
    step_count = 0
    all_visits = np.zeros(N_VENUES, dtype=np.float32)
    flash_events = 0
    satisfactions = []

    while True:
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(action)
        ep_reward += reward
        step_count += 1
        flash_events += info["flash_crowd_count"]
        satisfactions.append(info["satisfaction"])
        all_visits += env._state.visit_counts

        if terminated or truncated:
            break

    return {
        "total_reward": ep_reward,
        "mean_satisfaction": float(np.mean(satisfactions)),
        "flash_events": flash_events,
        "gini": gini_coefficient(all_visits),
        "top5_concentration": top_k_concentration(all_visits, k=5),
        "steps": step_count,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, required=True, help="Path to .zip model")
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    model_path = Path(args.model)
    if not model_path.exists():
        print(f"ERROR: model not found: {model_path}")
        sys.exit(1)

    print(f"Loading model from {model_path}")
    model = PPO.load(str(model_path), device="cpu")
    env = CrowdlessEnv()

    results = []
    for ep in range(args.episodes):
        r = run_eval_episode(model, env, seed=args.seed + ep)
        results.append(r)
        print(
            f"  ep {ep+1:2d}: reward={r['total_reward']:+.3f}  "
            f"sat={r['mean_satisfaction']:.3f}  "
            f"flash={r['flash_events']:2d}  "
            f"gini={r['gini']:.3f}"
        )

    def mean(key):
        return float(np.mean([r[key] for r in results]))

    print("\n── Summary ──────────────────────────────")
    print(f"  Mean total reward    : {mean('total_reward'):+.4f}")
    print(f"  Mean satisfaction    : {mean('mean_satisfaction'):.4f}")
    print(f"  Mean flash events/ep : {mean('flash_events'):.1f}")
    print(f"  Mean Gini            : {mean('gini'):.4f}")
    print(f"  Mean top-5 conc.     : {mean('top5_concentration'):.4f}")


if __name__ == "__main__":
    main()
