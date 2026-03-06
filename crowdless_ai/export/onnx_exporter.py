"""
Export a trained SB3 PPO actor to ONNX format.

The ActorWrapper extracts the policy network and rescales output
from tanh [-1,1] → [0, 50] (the penalty range).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn


class ActorWrapper(nn.Module):
    """
    Wraps the SB3 PPO policy actor network for ONNX export.
    Input:  (batch, 233)  — normalised observation
    Output: (batch, 91)   — penalties in [0, 50]
    """

    def __init__(self, policy):
        super().__init__()
        self.policy = policy

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        # SB3 MlpPolicy decomposition
        features = self.policy.features_extractor(obs)
        latent_pi, _ = self.policy.mlp_extractor(features)
        raw = self.policy.action_net(latent_pi)
        # Rescale tanh output [-1,1] → [0, 50]
        return (torch.tanh(raw) + 1.0) / 2.0 * 50.0


def export_to_onnx(
    model_path: str | Path,
    output_path: str | Path,
    obs_dim: int = 233,
    n_venues: int = 91,
    opset_version: int = 17,
) -> None:
    """
    Load a SB3 PPO .zip checkpoint and export the actor to ONNX.

    Parameters
    ----------
    model_path   : path to ppo_crowdless_final.zip
    output_path  : path for crowdless_penalty.onnx
    obs_dim      : observation dimension (233)
    n_venues     : action dimension (91)
    opset_version: ONNX opset (17)
    """
    from stable_baselines3 import PPO

    model = PPO.load(str(model_path), device="cpu")
    policy = model.policy
    policy.eval()

    actor = ActorWrapper(policy)
    actor.eval()

    dummy_input = torch.zeros(1, obs_dim, dtype=torch.float32)

    torch.onnx.export(
        actor,
        dummy_input,
        str(output_path),
        opset_version=opset_version,
        input_names=["observation"],
        output_names=["penalties"],
        dynamic_axes={
            "observation": {0: "batch"},
            "penalties": {0: "batch"},
        },
    )
    print(f"ONNX model exported to {output_path}")


def verify_parity(
    model_path: str | Path,
    onnx_path: str | Path,
    n_samples: int = 100,
    obs_dim: int = 233,
    tolerance: float = 1e-4,
) -> bool:
    """
    Run n_samples random observations through both PyTorch and ONNX backends
    and assert max absolute difference < tolerance.
    Returns True if parity check passes.
    """
    import onnxruntime as ort
    from stable_baselines3 import PPO

    model = PPO.load(str(model_path), device="cpu")
    policy = model.policy
    policy.eval()
    actor = ActorWrapper(policy)
    actor.eval()

    sess = ort.InferenceSession(str(onnx_path))

    rng = np.random.default_rng(42)
    obs_batch = rng.random((n_samples, obs_dim), dtype=np.float32) * 2 - 1

    max_diff = 0.0
    with torch.no_grad():
        torch_out = actor(torch.from_numpy(obs_batch)).numpy()

    onnx_out = sess.run(["penalties"], {"observation": obs_batch})[0]

    max_diff = float(np.abs(torch_out - onnx_out).max())
    passed = max_diff < tolerance
    print(
        f"Parity check: max abs diff = {max_diff:.2e} "
        f"({'PASS' if passed else 'FAIL'})"
    )
    return passed
