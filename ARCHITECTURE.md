# Crowdless AI Engine — Architecture Specification

## Problem: Flash Crowd Dynamics

The base Crowdless scoring function is:

```
Score = Proximity (0–30) + Discount Boost (0 or 40) + Preference Match (0–30)
```

When N users query the app simultaneously at hour h, all users with similar
preferences and locations receive the same top-ranked venue. If that venue has
low occupancy at h, it becomes the default "quiet" recommendation — and N
navigations drive it above its comfortable capacity within minutes.

The AI engine learns to subtract a penalty from each venue's score, steering
excess demand to under-utilised alternatives.

---

## RL Formulation

### State Space — 233 dimensions

| Slice | Dims | Feature | Normalisation |
|-------|------|---------|---------------|
| [0:91] | 91 | `occupancy_normalized[i]` | `occ[i] / 100.0` |
| [91:182] | 91 | `app_users_navigating[i]` | `nav_count[i] / 50.0` (cap 50) |
| [182] | 1 | `sin(2π·hour/24)` | [−1, 1] |
| [183] | 1 | `cos(2π·hour/24)` | [−1, 1] |
| [184] | 1 | `sin(2π·dow/7)` | [−1, 1] |
| [185] | 1 | `cos(2π·dow/7)` | [−1, 1] |
| [186] | 1 | `is_peak_hour` | {0, 1} |
| [187] | 1 | `is_weekend` | {0, 1} |
| [188:233] | 45 | per-category stats | see below |

**Category stats** (9 categories × 5 features):
- `mean_occ` — mean occupancy / 100
- `std_occ` — std dev / 100
- `venue_count / 91`
- `overcrowded_frac` — fraction with occ ≥ 75%
- `quiet_frac` — fraction with occ < 40%

### Action Space

```
Box(low=0, high=50, shape=(91,))
```

One continuous penalty per venue. Applied as:

```
adjusted_score[i] = max(0, base_score[i] - penalty[i])
```

### Reward Function

Per step (one simulated hour, 200 NPC users):

```
R = 1.0 · R_satisfaction  −  2.0 · R_crowding  −  0.5 · R_fairness

R_satisfaction  = mean(user_adjusted_score / 100)
R_crowding      = mean( max(0, occ[i] − 75)² / 900 )   for all 91 venues
R_fairness      = Gini(visit_counts)
```

**Crowding penalty rationale:**
- occ = 76% → excess = 1, penalty = 1/900 ≈ 0.001
- occ = 85% → excess = 10, penalty = 100/900 ≈ 0.111
- occ = 95% → excess = 20, penalty = 400/900 ≈ 0.444

The quadratic penalty makes 95% occupancy approximately 400× worse than 76%,
strongly discouraging the agent from tolerating near-flash-crowd conditions.

### Episode Structure

- Duration: 14 steps = 8 AM to 10 PM (one simulated day)
- 8 parallel environments (`make_vec_env`)
- Each step: 200 NPC users routed through the penalty-adjusted scoring

---

## NPC User Model

| Parameter | Value |
|-----------|-------|
| Count per step | 200 |
| Location | Bivariate Gaussian, μ = Syntagma (37.9755°N, 23.7348°E) |
| Std dev | σ_lat = 0.04°, σ_lng = 0.05° (≈ 4 km) |
| Clipping | Athens bbox [37.85, 38.12] × [23.60, 23.85] |
| Preference | quiet 55%, moderate 30%, busy 15% |
| Compliance | Uniform [0.5, 1.0] |
| Selection | Softmax temperature τ = 2.0 over top-10 scored venues |

---

## Algorithm: PPO

```python
PPO(
    "MlpPolicy",
    learning_rate = 3e-4,
    n_steps       = 2048,
    batch_size    = 256,
    n_epochs      = 10,
    gamma         = 0.99,
    gae_lambda    = 0.95,
    clip_range    = 0.2,
    ent_coef      = 0.01,   # prevents always-max-penalty collapse
    policy_kwargs = {"net_arch": [dict(pi=[256,256,128], vf=[256,256,128])]},
)
```

- Total timesteps: 2,000,000
- Checkpoint every 50K steps
- Eval every 25K steps (10 deterministic episodes)
- Training time: ~60–90 min on 8-core CPU

---

## ONNX Export

The SB3 actor network is wrapped in `ActorWrapper` which adds a final rescaling:

```
output = (tanh(action_net(mlp_extractor(features_extractor(obs)))) + 1) / 2 × 50
```

This maps the raw neural network output ([-1, 1] after tanh) to penalties in [0, 50].

Verification: 100 random observations, max absolute difference < 1e-4.

---

## FastAPI Inference Server

```
POST /penalty
  Content-Type: application/json
  Body: { "observation": [float × 233] }

Response: { "penalties": [float × 91] }
```

Median latency: ~2 ms. Timeout in TypeScript client: 50 ms.

---

## TypeScript Integration

`scoreVenuesWithAI()` is a drop-in async replacement for `scoreVenues()`:

1. Build 233-dim observation from venue data + current hour + day
2. Call `PenaltyClient.infer(obs)` — 50 ms timeout, zero-penalty fallback
3. Subtract penalties from base scores, re-sort, return `ScoredVenue[]`

Zero changes to any existing Crowdless component file.

---

## Expected Outcomes (after 2M timestep training)

| Metric | Baseline | AI (target) |
|--------|----------|-------------|
| Flash crowd events / ep | ~8–12 | ~2–4 (−70%) |
| Gini coefficient | ~0.55 | ~0.30 |
| User satisfaction | 1.0× | 0.90–0.95× |
| Top-5 venue concentration | ~60% | ~30% |
