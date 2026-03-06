"""
FastAPI inference server for the Crowdless penalty model.

Usage:
  uvicorn scripts.serve:app --host 0.0.0.0 --port 8000
  # or from the project root:
  python scripts/serve.py

POST /penalty
  Body: { "observation": [float × 233] }
  Response: { "penalties": [float × 91] }

Median latency: ~2ms on a modern CPU.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, field_validator

ROOT = Path(__file__).parent.parent
ONNX_PATH = ROOT / "models" / "final" / "crowdless_penalty.onnx"

OBS_DIM = 233
N_VENUES = 91

app = FastAPI(title="Crowdless Penalty Inference API", version="1.0.0")

# Lazy-load the ONNX session
_session = None


def _get_session():
    global _session
    if _session is None:
        import onnxruntime as ort
        if not ONNX_PATH.exists():
            raise RuntimeError(
                f"ONNX model not found at {ONNX_PATH}. "
                "Run `python scripts/export_onnx.py` first."
            )
        _session = ort.InferenceSession(str(ONNX_PATH))
    return _session


class PenaltyRequest(BaseModel):
    observation: list[float]

    @field_validator("observation")
    @classmethod
    def check_length(cls, v: list[float]) -> list[float]:
        if len(v) != OBS_DIM:
            raise ValueError(f"observation must have {OBS_DIM} elements, got {len(v)}")
        return v


class PenaltyResponse(BaseModel):
    penalties: list[float]


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "obs_dim": OBS_DIM, "n_venues": N_VENUES}


@app.post("/penalty", response_model=PenaltyResponse)
def infer_penalty(req: PenaltyRequest) -> PenaltyResponse:
    try:
        sess = _get_session()
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e))

    obs = np.array(req.observation, dtype=np.float32).reshape(1, OBS_DIM)
    penalties = sess.run(["penalties"], {"observation": obs})[0]
    return PenaltyResponse(penalties=penalties[0].tolist())


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("scripts.serve:app", host="0.0.0.0", port=8000, reload=False)
