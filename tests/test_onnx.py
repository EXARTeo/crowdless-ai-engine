"""
ONNX vs. PyTorch output parity test.

Skipped automatically if the ONNX model file doesn't exist yet
(i.e. before training and export have been run).
"""
from pathlib import Path
import numpy as np
import pytest

MODEL_PATH = Path(__file__).parent.parent / "models" / "final" / "ppo_crowdless_final.zip"
ONNX_PATH  = Path(__file__).parent.parent / "models" / "final" / "crowdless_penalty.onnx"

requires_model = pytest.mark.skipif(
    not MODEL_PATH.exists(),
    reason="Trained model not found — run train.py first",
)
requires_onnx = pytest.mark.skipif(
    not ONNX_PATH.exists(),
    reason="ONNX model not found — run export_onnx.py first",
)


@requires_model
@requires_onnx
def test_onnx_pytorch_parity():
    """Max absolute difference between PyTorch and ONNX < 1e-4."""
    from crowdless_ai.export.onnx_exporter import verify_parity
    passed = verify_parity(MODEL_PATH, ONNX_PATH, n_samples=100)
    assert passed, "ONNX parity check failed (max diff >= 1e-4)"


@requires_onnx
def test_onnx_output_shape():
    import onnxruntime as ort
    sess = ort.InferenceSession(str(ONNX_PATH))
    obs = np.random.rand(1, 233).astype(np.float32)
    output = sess.run(["penalties"], {"observation": obs})[0]
    assert output.shape == (1, 91), f"Unexpected output shape: {output.shape}"


@requires_onnx
def test_onnx_output_in_range():
    import onnxruntime as ort
    sess = ort.InferenceSession(str(ONNX_PATH))
    rng = np.random.default_rng(42)
    obs = rng.random((10, 233)).astype(np.float32) * 2 - 1
    penalties = sess.run(["penalties"], {"observation": obs})[0]
    assert penalties.min() >= -1e-3, "Penalties below 0"
    assert penalties.max() <= 50.0 + 1e-3, "Penalties above 50"


@requires_onnx
def test_onnx_batch_inference():
    import onnxruntime as ort
    sess = ort.InferenceSession(str(ONNX_PATH))
    # Test that batch inference produces the same result as individual inference
    rng = np.random.default_rng(7)
    obs = rng.random((5, 233)).astype(np.float32)
    batch_out = sess.run(["penalties"], {"observation": obs})[0]
    for i in range(5):
        single_out = sess.run(["penalties"], {"observation": obs[i:i+1]})[0]
        np.testing.assert_allclose(batch_out[i], single_out[0], atol=1e-5)
