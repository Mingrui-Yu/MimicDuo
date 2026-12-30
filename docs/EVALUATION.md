# Evaluation Guide

MimicDuo evaluates deployed EMA policy checkpoints outside the training engine under one common evaluation reward (without training-specific capsule or boundary shaping terms), matching Sections 5.1 and 5.7 of the paper. Every motion starts from raw frame 0 with no initial-pose correction.

---

## 1. Standardized Evaluation Suites

| Suite | Scope | Simulator & Contact Mode | Default Parallelism | Purpose |
| :--- | :--- | :--- | :---: | :--- |
| **BONES-SEED scON** *(Primary)* | All 129,514 motions | MuJoCo-Warp 4.1.0 (`50 Hz`, `5 ms` substeps), **body self-collision forces enabled** | `8,192` *(up to 10,240 on 32 GB GPUs; 16,384 on 48 GB+)* | Primary full-library tracking quality, failure count, local/global MPJPE, and self-contact rate. |
| **BONES-SEED scOFF** *(Supplementary)* | All 129,514 motions | MuJoCo-Warp 4.1.0, self-collision detection only (forces disabled) | `10,240` *(16,384 on 48 GB+ GPUs)* | Direct comparison against prior work reported without body self-collision forces. |
| **MotrixGrad 129k** | All 129,514 motions | Native MotrixGrad solver + passive capsule check | `16,384` | Paired clip-by-clip cross-simulator agreement against MuJoCo-Warp scON. |
| **LAFAN1 (Unseen Library)** | 40 long motions | MuJoCo-Warp 4.1.0 (`scOFF` matching paper Table 5; optional `scON` via `--self-collision-physics`) | `40` | Zero-shot generalization to unseen motions outside BONES-SEED. |
| **External Push Perturbations** | 2,048 stratified clips | MuJoCo-Warp 4.1.0 (`scOFF`), root velocity impulses every 2.5 s | `512` | Perturbation recovery under clean, light (`±0.5 m/s`, `±1.0 rad/s`), and strong (`±1.0 m/s`, `±2.0 rad/s`) pushes. |
| **Hard-Tail (2,446 Clips)** | 2,446 hard motions | Derived from per-clip MuJoCo-Warp `scON` output (`--save-per-clip`) | — | Long-tail return distribution, median/1st-percentile return, and failure rate on the hardest subset of the 129,514 catalog. |

---

## 2. Metrics and Failure Criteria

- **Normalized return**: Per-step tracking reward summed over surviving steps and divided by `r_max * (L_i - 1)` (`r_max = 0.1`), averaged across all 129,514 motions. Early falls reduce the numerator while keeping the denominator fixed.
- **Local and global MPJPE**: Mean Euclidean distance across the 14 tracked body origins. Local MPJPE aligns horizontal root position and yaw to measure pose accuracy; global MPJPE applies no alignment and captures accumulated root translation and yaw drift.
- **Self-contact rate**: Fraction of executed steps with at least one pair of bodies in self-contact.
- **Standard vs. strict failure criteria**:
  - **Standard criterion**: A clip fails if pelvis height deviation exceeds `0.25 m` or vertical gravity-direction deviation exceeds `0.8` at any step.
  - **Strict criterion**: Additionally requires that full 3D root-orientation error exceed `57°` for at most `10` steps in total, catching orientation deviations in full-rotation motions that survive height and upright checks.

---

## 3. Running Evaluations

### All-in-One Evaluation Launcher (`configs/eval.sh`)

```bash
BONES_PT=/path/to/bones_seed_129514_compact.pt \
CKPT=runs/mimicduo_s0/ckpt/ckpt_035000.pt \
OUT_DIR=eval_out/s0_35k \
LAFAN1_DIR=/path/to/lafan1_g1_csv_dir \
SAVE_PER_CLIP=1 RUN_LAFAN1=1 RUN_PUSH=1 \
  bash configs/eval.sh
```

By default, `configs/eval.sh` runs `SCON_NUM_ENVS=8192` (~26 GiB VRAM on 32 GB GPUs; up to `10240` fits solo on a 32 GB RTX 5090), `SCOFF_NUM_ENVS=10240`, and `MOTRIXGRAD_NUM_ENVS=16384`; per-clip deterministic rollouts are invariant to batch parallelism. On 24 GB GPUs, set `SCON_NUM_ENVS=6144` and `SCOFF_NUM_ENVS=8192`. Passing `SAVE_PER_CLIP=1` records per-clip metrics required for 2,446-clip Hard-Tail quantiles and clip-by-clip cross-simulator pairing. For LAFAN1, `LAFAN1_SC_PHYSICS=0` (`scOFF`, default) matches paper Table 5; set `LAFAN1_SC_PHYSICS=1` to enable body self-collision forces on LAFAN1.

`RUN_LAFAN1=1` requires `LAFAN1_DIR`, a directory with the 40 Unitree G1 LAFAN1 CSVs (30 Hz). They are available from [`lvhaidong/LAFAN1_Retargeting_Dataset`](https://huggingface.co/datasets/lvhaidong/LAFAN1_Retargeting_Dataset) (needs the `data` extra):

```bash
uv run hf download lvhaidong/LAFAN1_Retargeting_Dataset --repo-type dataset \
  --include "g1/*.csv" --local-dir data/raw/lafan1
# then pass LAFAN1_DIR=data/raw/lafan1/g1
```

### Individual Evaluators

```bash
# 1. MuJoCo-Warp BONES-SEED 129,514 (scON — primary; 8,192–10,240 envs on 32 GB GPUs)
uv run scripts/eval_bones_unified.py \
  --method mimicduo \
  --ckpt runs/mimicduo_s0/ckpt/ckpt_035000.pt \
  --dataset bones_seed \
  --motion-pt /path/to/bones_seed_129514_compact.pt \
  --policy-mode ema \
  --num-envs 8192 \
  --self-collision-physics \
  --save-per-clip \
  --out eval_out/s0_35k/mjwarp_scON.json

# 2. MuJoCo-Warp BONES-SEED 129,514 (scOFF — supplementary)
uv run scripts/eval_bones_unified.py \
  --method mimicduo \
  --ckpt runs/mimicduo_s0/ckpt/ckpt_035000.pt \
  --dataset bones_seed \
  --motion-pt /path/to/bones_seed_129514_compact.pt \
  --policy-mode ema \
  --num-envs 10240 \
  --save-per-clip \
  --out eval_out/s0_35k/mjwarp_scOFF.json

# 3. Native MotrixGrad 129,514 (for paired cross-simulator check)
uv run scripts/eval_bones_motrixgrad.py \
  --method mimicduo \
  --ckpt runs/mimicduo_s0/ckpt/ckpt_035000.pt \
  --dataset bones_seed \
  --motion-pt /path/to/bones_seed_129514_compact.pt \
  --policy-mode ema \
  --num-envs 16384 \
  --save-per-clip \
  --out eval_out/s0_35k/motrixgrad_129k.json

# 4. Clip-by-clip cross-simulator agreement audit
uv run scripts/eval_sim2sim_gap.py \
  --motrixgrad-json eval_out/s0_35k/motrixgrad_129k.json \
  --mjwarp-json eval_out/s0_35k/mjwarp_scON.json \
  --out eval_out/s0_35k/sim2sim_gap.json

# 5. Unseen LAFAN1 40-clip library (scOFF matching paper Table 5; add --self-collision-physics for scON)
uv run scripts/eval_bones_unified.py \
  --method mimicduo \
  --ckpt runs/mimicduo_s0/ckpt/ckpt_035000.pt \
  --dataset lafan1 \
  --motion-pt /path/to/lafan1_dir \
  --policy-mode ema \
  --num-envs 40 \
  --out eval_out/s0_35k/lafan1_scOFF.json

# 6. External push perturbations (2,048 clips, scOFF)
uv run scripts/eval_push_robustness.py \
  --method mimicduo \
  --ckpt runs/mimicduo_s0/ckpt/ckpt_035000.pt \
  --dataset bones_seed \
  --motion-pt /path/to/bones_seed_129514_compact.pt \
  --subset 2048 \
  --num-envs 512 \
  --policy-mode ema \
  --seed 0 \
  --out eval_out/s0_35k/push_robustness.json
```

---

## 4. Stateless Deterministic Push Perturbation Table

In `scripts/eval_push_robustness.py`, external root impulses are drawn from a stateless deterministic table keyed by random seed, perturbation profile, clip index, and push index, and its SHA-256 digest is written to the output JSON. Every shared clip prefix therefore receives identical impulses regardless of batch parallelism, clip scheduling order, or early terminations in other environments, supporting paired comparisons across checkpoints.

For full reference benchmark tables, interactive curves, and per-seed results across all baselines, see the [project page](https://mimicduo.github.io).
