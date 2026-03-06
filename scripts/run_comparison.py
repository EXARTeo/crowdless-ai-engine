"""
Baseline vs. AI simulation comparison.

Usage:
  python scripts/run_comparison.py                        # baseline only
  python scripts/run_comparison.py --model models/final/ppo_crowdless_final.zip
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from crowdless_ai.simulation.comparison import run_comparison, print_comparison_table


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default=None,
                        help="Path to trained .zip model (optional)")
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    agent = None
    if args.model:
        from stable_baselines3 import PPO
        model_path = Path(args.model)
        if not model_path.exists():
            print(f"ERROR: model not found: {model_path}")
            sys.exit(1)
        print(f"Loading AI model from {model_path}")
        agent = PPO.load(str(model_path), device="cpu")

    print(f"\nRunning {args.episodes} episodes per policy ...\n")
    summary = run_comparison(agent, n_episodes=args.episodes, seed_start=args.seed)

    print_comparison_table(summary)

    if not args.model:
        print("\n(Run with --model <path> to include AI agent comparison)")


if __name__ == "__main__":
    main()
