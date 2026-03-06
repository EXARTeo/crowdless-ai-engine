"""
Train the Crowdless PPO agent.

Usage:
  python scripts/train.py                    # full 2M steps
  python scripts/train.py --timesteps 10000  # smoke test
"""
import argparse
import sys
from pathlib import Path

# Allow running from the project root
sys.path.insert(0, str(Path(__file__).parent.parent))

from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.callbacks import CheckpointCallback, EvalCallback

from crowdless_ai.env.crowdless_env import CrowdlessEnv

ROOT = Path(__file__).parent.parent
CHECKPOINT_DIR = ROOT / "models" / "checkpoints"
FINAL_DIR = ROOT / "models" / "final"
LOG_DIR = ROOT / "models" / "logs" / "tensorboard"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--timesteps", type=int, default=2_000_000)
    parser.add_argument("--n-envs", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    FINAL_DIR.mkdir(parents=True, exist_ok=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Training PPO for {args.timesteps:,} timesteps with {args.n_envs} envs")

    env = make_vec_env(CrowdlessEnv, n_envs=args.n_envs, seed=args.seed)
    eval_env = make_vec_env(CrowdlessEnv, n_envs=1, seed=args.seed + 999)

    checkpoint_cb = CheckpointCallback(
        save_freq=max(50_000 // args.n_envs, 1),
        save_path=str(CHECKPOINT_DIR),
        name_prefix="ppo_crowdless",
        verbose=1,
    )

    eval_cb = EvalCallback(
        eval_env,
        best_model_save_path=str(FINAL_DIR),
        log_path=str(LOG_DIR),
        eval_freq=max(25_000 // args.n_envs, 1),
        n_eval_episodes=10,
        deterministic=True,
        verbose=1,
    )

    model = PPO(
        "MlpPolicy",
        env,
        learning_rate=3e-4,
        n_steps=2048,
        batch_size=256,
        n_epochs=10,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.01,
        verbose=1,
        tensorboard_log=str(LOG_DIR),
        seed=args.seed,
        policy_kwargs={
            "net_arch": dict(pi=[256, 256, 128], vf=[256, 256, 128])
        },
    )

    model.learn(
        total_timesteps=args.timesteps,
        callback=[checkpoint_cb, eval_cb],
    )

    final_path = FINAL_DIR / "ppo_crowdless_final"
    model.save(str(final_path))
    print(f"Training complete. Model saved to {final_path}.zip")


if __name__ == "__main__":
    main()
