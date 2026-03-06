"""
Export the final PPO model to ONNX and verify parity.

Usage:
  python scripts/export_onnx.py
  python scripts/export_onnx.py --model models/final/best_model.zip
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from crowdless_ai.export.onnx_exporter import export_to_onnx, verify_parity

ROOT = Path(__file__).parent.parent
DEFAULT_MODEL = ROOT / "models" / "final" / "ppo_crowdless_final.zip"
DEFAULT_OUTPUT = ROOT / "models" / "final" / "crowdless_penalty.onnx"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default=str(DEFAULT_MODEL))
    parser.add_argument("--output", type=str, default=str(DEFAULT_OUTPUT))
    parser.add_argument("--verify-samples", type=int, default=100)
    args = parser.parse_args()

    model_path = Path(args.model)
    output_path = Path(args.output)

    if not model_path.exists():
        print(f"ERROR: model file not found: {model_path}")
        sys.exit(1)

    output_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"Exporting {model_path} → {output_path}")
    export_to_onnx(model_path, output_path)

    print(f"Verifying parity with {args.verify_samples} random observations ...")
    passed = verify_parity(model_path, output_path, n_samples=args.verify_samples)
    sys.exit(0 if passed else 1)


if __name__ == "__main__":
    main()
