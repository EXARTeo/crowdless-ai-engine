# Crowdless AI Engine

Reinforcement Learning engine that distributes user traffic across Athens venues,
preventing flash-crowd events caused by the standard recommendation algorithm.

## Overview

The standard Crowdless app scores venues 0–100 using proximity, discounts, and
preference matching. When many users run the app simultaneously, all get the same
top-scored "quiet" venue — creating the very crowding they wanted to avoid.

This engine trains a PPO agent to output a `penalty_score[91]` vector subtracted
from base scores before ranking, actively steering users to under-utilized venues.

## Setup

```bash
pip install -r requirements.txt
```

## Workflow

### 1. Export venue data

```bash
python scripts/export_venues.py
```

Parses `../Crowdless/src/data/mockVenues.ts` and writes `data/venues.json`
(91 venues, no Node.js required).

### 2. Verify the environment

```bash
python -c "
from gymnasium.utils.env_checker import check_env
from crowdless_ai.env.crowdless_env import CrowdlessEnv
check_env(CrowdlessEnv())
print('Environment OK')
"
```

### 3. Run unit tests

```bash
pytest tests/ -v
```

Tests skip ONNX parity checks until a model is trained.

### 4. Train (smoke test, ~2 min)

```bash
python scripts/train.py --timesteps 10000
```

### 4b. Full training (~60–90 min on 8-core CPU)

```bash
python scripts/train.py --timesteps 2000000
```

Saves checkpoints to `models/checkpoints/` every 50K steps.
Best model (by eval reward) saved to `models/final/best_model.zip`.

### 5. Monitor training

```bash
tensorboard --logdir models/logs/tensorboard/
```

### 6. Evaluate a checkpoint

```bash
python scripts/evaluate.py --model models/final/best_model.zip --episodes 20
```

### 7. Baseline vs. AI comparison

```bash
# Baseline only (no trained model needed)
python scripts/run_comparison.py

# With AI agent
python scripts/run_comparison.py --model models/final/best_model.zip
```

Expected improvements over baseline:
- Flash crowd events: −70%
- Gini coefficient: ~0.55 → ~0.30
- User satisfaction: −5% to −10% (acceptable tradeoff)

### 8. Export to ONNX

```bash
python scripts/export_onnx.py
```

Exports `models/final/crowdless_penalty.onnx` and runs parity verification
(max diff < 1e-4 across 100 random observations).

### 9. Start inference server

```bash
uvicorn scripts.serve:app --host 0.0.0.0 --port 8000
```

Test:
```bash
curl -X POST http://localhost:8000/penalty \
  -H "Content-Type: application/json" \
  -d '{"observation": ['"$(python3 -c "print(','.join(['0.0']*233))"'"']}'
```

## Directory Structure

```
My_Crowdless_Ai/
├── data/venues.json              — 91 Athens venues (generated)
├── crowdless_ai/
│   ├── env/crowdless_env.py      — Gymnasium environment (233-dim obs, 91-dim act)
│   ├── env/npc_user.py           — NPC user model (200 users/step)
│   ├── env/venue_state.py        — Live occupancy tracker
│   ├── reward/reward_calculator.py — R_sat, R_crowd, R_fair
│   ├── simulation/baseline_engine.py — Python port of scoreVenues()
│   ├── simulation/comparison.py  — Baseline vs. AI metrics
│   ├── export/onnx_exporter.py   — SB3 PPO → ONNX
│   └── utils/                    — Haversine, occupancy loader, metrics
├── scripts/                      — train, evaluate, compare, export, serve
├── integration/                  — TypeScript drop-in integration files
├── tests/                        — pytest suite
└── models/                       — checkpoints, final model, TensorBoard logs
```

## Architecture

See `ARCHITECTURE.md` for the full mathematical specification.

## Integration with Crowdless App

The `integration/` directory contains a drop-in TypeScript integration:

- `penalty_client.ts` — calls `/penalty` with 50 ms timeout, zero-penalty fallback
- `ai_recommendation_engine.ts` — async `scoreVenuesWithAI()` replacing `scoreVenues()`

No files in `../Crowdless/` are modified.
