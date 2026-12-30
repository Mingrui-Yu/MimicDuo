# MimicDuo

**Co-Designed Differentiable Physics and Policy Learning for General Humanoid Motion Tracking in Minutes**

English | [中文](README_zh.md)

[![arXiv](https://img.shields.io/badge/arXiv-2612.45358-b31b1b.svg)](https://arxiv.org/abs/2612.45358)
[![Project Page](https://img.shields.io/badge/Project-Page-0D9488.svg)](https://mimicduo.github.io)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB.svg)](docs/INSTALL_AND_DATA.md)
[![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0-red.svg)](LICENSE)

[Paper (arXiv)](https://arxiv.org/abs/2612.45358) · [Project Page & Interactive Results](https://mimicduo.github.io) · [Install & Data](docs/INSTALL_AND_DATA.md) · [Training](docs/TRAINING.md) · [Evaluation](docs/EVALUATION.md) · [Architecture](docs/ARCHITECTURE.md)

**Platforms:** **NVIDIA CUDA (this repo)** · [AMD ROCm (`MimicDuo-ROCm`)](https://github.com/mimicduo/MimicDuo-ROCm) · [Apple Silicon Metal (`MimicDuo-Metal`)](https://github.com/mimicduo/MimicDuo-Metal)

![MimicDuo minute-level convergence, overall profile, and training compute on a single RTX 5090](docs/assets/fig1_teaser_en.png)

---

## Overview

Training a single whole-body humanoid tracking policy on a hundred thousand motions faces a mismatch between two time scales: local pose errors can be corrected as they appear, whereas falls often originate from yaw or gait-phase drift that began seconds earlier. Short-window differentiable simulation provides accurate analytic gradients over tens of steps but cannot see long-horizon drift, while learned world models screen the library cheaply on approximate dynamics.

**MimicDuo** resolves this mismatch without a world model by letting reached states—rather than gradients—cross the long horizon, co-designing two-horizon policy learning with **MotrixGrad**, a differentiable rigid-body solver specialized to the fixed topology of the Unitree G1.

![Two-horizon training loop on MotrixGrad](docs/assets/fig2_loop_en.png)

- **Two-horizon training in one physics simulation.** Over the long horizon, full-clip forward rollouts of a deterministic policy locate instabilities and record the states reached prior to failure together with proprioceptive history. Over the short horizon, a stochastic policy branches from those pre-failure states and optimizes maximum-entropy analytic physics gradients over windows of up to 0.48 s, backed by a 32-bin histogram-loss Gaussian (HL-Gauss) distributional value network.
- **MotrixGrad differentiable rigid-body solver.** Discrete impulse balance with sparse Newton–Cholesky solves and implicit adjoint differentiation reaches 6.67 million environment steps per second forward throughput (5.2× MuJoCo-Warp on an RTX 5090) and 0.74 GiB forward-plus-backward engine memory, allowing full-library screening and short-window backpropagation to share a single consumer GPU (19.1 GiB peak training memory).
- **Minute-level full-library quality.** Evaluated in independent MuJoCo-Warp with body self-collision forces enabled (scON) on all **129,514** BONES-SEED motions, a single MimicDuo training run on one RTX 5090 surpasses the fastest world-model baseline (XMimic-v6) in return, failures, global trajectory error, and self-contact rate at about **85 seconds** (effectively equal delivery time). After about **15 minutes**, all three seeds reach **zero failures** under the standard criterion across three simulators, with about **30%** lower global mean per-joint position error (MPJPE) and the highest zero-shot return on the unseen LAFAN1 library.

Full benchmark tables, interactive convergence curves, ablation analyses, and continuous real-robot Unitree G1 backflip footage are available on the [project page](https://mimicduo.github.io).

---

## Quick Start

All dependency management and script execution use [`uv`](https://docs.astral.sh/uv/).

### 1. Install and Verify Prebuilt Wheels

```bash
git clone https://github.com/mimicduo/MimicDuo.git
cd MimicDuo

# Core training environment (installs prebuilt motrixgrad + motrixgrad-g1-cu13 wheels)
uv sync

# Optional: MuJoCo-Warp evaluation + BONES-SEED data preparation dependencies
# (pass all extras in one command; a later `uv sync` removes extras it does not list)
uv sync --extra eval --extra data

# Verify MotrixGrad binary wheels (for local builds, pass MOTRIXGRAD_DIST=/path/to/wheels and then
# `export UV_NO_SYNC=1`, otherwise the next `uv run` restores the bundled wheels)
make build

# Run unit tests
make test
```

### 2. Prepare Data, Offline Prior Tables, and Optional Fast Cache

Prepare the canonical 129,514-clip BONES-SEED archive from HuggingFace (`bones-studio/seed`) and build (or download from the `v0.1.0` Release) the validated offline prior sampling tables (see [docs/INSTALL_AND_DATA.md](docs/INSTALL_AND_DATA.md) for full details):

```bash
# 1. Download & pack BONES-SEED 129,514 (requires the `data` extra from step 1 and HF_TOKEN)
uv run scripts/prepare_bones_seed.py download --data-dir data/raw/bones_seed
uv run scripts/prepare_bones_seed.py pack \
  --data-dir data/raw/bones_seed \
  --out data/library/bones_seed_129514_compact.pt

# 2. Build offline prior tables directly from the compact .pt (~3 s on CPU; or download from v0.1.0 Release)
uv run scripts/build_prior_tables.py \
  --bones-pt data/library/bones_seed_129514_compact.pt \
  --out data/library/bones_seed_129514_prior_tables.pt
```

To minimize process startup and first-pass screening latency, optionally export a memory-mapped cache and pre-warm the Triton compilation cache:

```bash
uv run scripts/prepare_fast_cache.py \
  --bones-pt /path/to/bones_seed_129514_compact.pt \
  --prior-tables /path/to/bones_seed_129514_prior_tables.pt \
  --out-dir /dev/shm/mimicduo_bones_cache \
  --seeds 0,1,2

uv run scripts/warmup_cache.py \
  --bones-mmap-dir /dev/shm/mimicduo_bones_cache
```

### 3. Train

Both the memory-mapped cache entry point and the direct compact `.pt` entry point run the identical single-run training configuration:

```bash
# Option A: memory-mapped cache (prior tables auto-discovered inside MMAP_DIR)
MMAP_DIR=/dev/shm/mimicduo_bones_cache OUT_DIR=runs/mimicduo_s0 SEED=0 \
  bash configs/train.sh

# Option B: direct compact .pt + offline prior sampling tables
BONES_PT=/path/to/bones_seed_129514_compact.pt \
PRIOR_TABLES=/path/to/bones_seed_129514_prior_tables.pt \
OUT_DIR=runs/mimicduo_s0 SEED=0 \
  bash configs/train.sh
```

To inspect all training options directly:

```bash
uv run mimicduo-train --help
```

### 4. Evaluate

Run the standardized evaluation suite (MuJoCo-Warp scON and scOFF on 129,514 BONES-SEED motions, MotrixGrad cross-simulator check, unseen LAFAN1 library, and strong external push perturbations):

```bash
BONES_PT=/path/to/bones_seed_129514_compact.pt \
CKPT=runs/mimicduo_s0/ckpt/ckpt_035000.pt \
OUT_DIR=eval_out/s0_35k \
LAFAN1_DIR=/path/to/lafan1_g1_csv_dir \
SAVE_PER_CLIP=1 RUN_LAFAN1=1 RUN_PUSH=1 \
  bash configs/eval.sh
```

`RUN_LAFAN1=1` needs the LAFAN1 G1 CSVs; see [docs/EVALUATION.md](docs/EVALUATION.md) for the download command. Individual evaluators can also be invoked directly via `uv run scripts/...` (see [docs/EVALUATION.md](docs/EVALUATION.md)).

---

## Repository Layout

```text
MimicDuo/
├── mimicduo/
│   ├── engine/         # Thin adapters forwarding to prebuilt motrixgrad / motrixgrad-g1-cu13 wheels
│   ├── data/           # Compact .pt and memory-mapped motion loaders, canonical fingerprint, push table
│   ├── nn/             # Symmetry-structured policy and HL-Gauss value networks, NorMuon, EMA
│   ├── curriculum/     # Failure curriculum, incremental screening, continuing state streams, priors
│   └── train/          # Configuration, two-horizon CUDA-graph training loop, CLI (mimicduo-train)
├── assets/             # Unitree G1 MJCF model for cross-simulator evaluation and unit tests
├── wheels/             # Bundled prebuilt motrixgrad + motrixgrad-g1-cu13 binary wheels and SHA256SUMS.txt
├── configs/            # Canonical launchers: train.sh and eval.sh
├── scripts/            # Data prep, cache warmup, unified evaluators, cross-simulator gap, profiling
├── results/            # Canonical 129,514-clip BONES-SEED catalog fingerprint
├── tests/              # Engine correctness, adjoint gradients, symmetry equivalence, and curriculum tests
└── docs/               # Developer guides and paper figures
```

## Documentation

| Guide | Scope |
| :--- | :--- |
| [docs/INSTALL_AND_DATA.md](docs/INSTALL_AND_DATA.md) | Environment setup with `uv`, prebuilt wheel verification, BONES-SEED `.pt` schema, catalog fingerprints, offline prior tables, memory-mapped cache, and warmup. |
| [docs/TRAINING.md](docs/TRAINING.md) | Canonical single-run training specification: MotrixGrad dynamics, deployable policy and privileged value observations, two-phase window schedule, optimization, and screening. |
| [docs/EVALUATION.md](docs/EVALUATION.md) | Standardized evaluation protocol: MuJoCo-Warp scON/scOFF, MotrixGrad cross-simulator agreement, LAFAN1 unseen library, strong external push, and 2,446-clip Hard-Tail subset. |
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | Codebase map, MotrixGrad sparse Newton–Cholesky and implicit adjoint design, two-horizon CUDA-graph loop, symmetry-structured linear layers, and profiling. |

---

## Citation

If you find MimicDuo useful in your research, please cite:

```bibtex
@misc{jia2026mimicduo,
  title         = {{MimicDuo}: Co-Designed Differentiable Physics and Policy Learning for General Humanoid Motion Tracking in Minutes},
  author        = {Yufei Jia and Zhanxiang Cao and Simiao Wang and Zifan Wang and Meng Li and Heng Zhang and Hanqing Cui and Yue Gao and Mingrui Yu},
  year          = {2026},
  eprint        = {2612.45358},
  archivePrefix = {arXiv},
  primaryClass  = {cs.RO},
  url           = {https://arxiv.org/abs/2612.45358}
}
```

## License

This repository is released under the **MIT + NO CLAUDE License (MITNC-1.0)**. See [LICENSE](LICENSE) for full terms.
