# Installation and Data Preparation

This guide covers environment prerequisites, dependency setup with `uv` using the bundled prebuilt `motrixgrad` + `motrixgrad-g1-cu13` CUDA 13 binary wheels in `wheels/`, constructing the canonical 129,514-clip BONES-SEED catalog from HuggingFace, building or downloading offline prior sampling tables (`PRIOR_TABLES`), creating the optional memory-mapped cache, and pre-warming the compilation cache.

> **Robot Topology Scope:** The bundled `MotrixGrad` engine (`motrixgrad-g1-cu13`) is specialized for the Unitree G1 humanoid; a general-topology version is not publicly available at this time. To migrate to other robots, please contact us at https://www.motphys.com/en/contact/ or use the open-source [NablaEngine](https://github.com/sailab-ai/NablaEngine).

---

## 1. Prerequisites

| Component | Requirement | Notes |
| :--- | :--- | :--- |
| **Operating System** | Linux x86\_64 | POSIX shared memory (`/dev/shm`) is recommended for the optional memory-mapped cache. |
| **GPU & CUDA** | NVIDIA GPU (`sm_75`/`80`/`86`/`89`/`90`/`100`/`103`/`120`) with 24–32 GB+ VRAM (e.g., RTX 4090, RTX 5090, RTX 6000D, A100, H100, B200) and CUDA 13 PyTorch | Peak full-library training memory is 19.14 GiB. Prebuilt `motrixgrad-g1-cu13` wheels require no local `nvcc` compilation. |
| **Disk Space** | ~40 GB free space | `g1.tar.gz` (23.5 GB) + `bones_seed_129514_compact.pt` (6.3 GB) + optional mmap cache (6.3 GB). |
| **Package Manager** | [`uv`](https://docs.astral.sh/uv/) | Manages Python 3.11+ and project dependencies cleanly without global environments. |

---

## 2. Environment Setup and Wheel Verification

Install dependencies (including the bundled `motrixgrad` and `motrixgrad-g1-cu13` wheels from `wheels/` via `[tool.uv] find-links = ["wheels"]`) with `uv`:

```bash
git clone https://github.com/mimicduo/MimicDuo.git
cd MimicDuo

# Core training environment (auto-installs wheels/motrixgrad + wheels/motrixgrad-g1-cu13)
uv sync

# Optional extras: `eval` = MuJoCo-Warp evaluation (mujoco, mujoco-warp, warp-lang),
# `data` = BONES-SEED download/parquet (huggingface-hub, pyarrow).
# Pass all extras in one command; a later `uv sync` removes extras it does not list.
uv sync --extra eval --extra data

# Verify bundled MotrixGrad binary wheels
make build
```

Verify wheel checksums and unit tests:

```bash
(cd wheels && sha256sum -c SHA256SUMS.txt)
make test
# Or directly:
uv run pytest -v tests/
```

---

## 3. Building the Canonical BONES-SEED 129,514 Dataset

MimicDuo trains and evaluates on the **129,514** Unitree G1 BONES-SEED motions matching the public MimicNow index (`47,334,592` frames, `262.97` hours at 50 Hz, including `_M` sagittal mirrors).

### Step 3.1: Request Access to BONES-SEED on HuggingFace

1. Visit [`bones-studio/seed`](https://huggingface.co/datasets/bones-studio/seed) on HuggingFace and accept the dataset license (*Motion Data by Bones Studio*).
2. Create a HuggingFace read token and export it in your shell:

```bash
export HF_TOKEN=hf_your_token_here
```

### Step 3.2: Download Raw Archive, Metadata, and Canonical 129,514 Index

`scripts/prepare_bones_seed.py download` fetches the pinned `g1.tar.gz` (23.5 GB), `metadata/seed_metadata_v004.parquet`, and MimicNow's canonical `bones_seed_paper_129514_indices.txt`, verifying LFS SHA-256 checksums automatically:

```bash
uv run scripts/prepare_bones_seed.py download \
  --data-dir data/raw/bones_seed
```

### Step 3.3: Resample (120 Hz -> 50 Hz), Pack `.pt`, and Verify Fingerprints

`scripts/prepare_bones_seed.py pack` streams `g1.tar.gz` directly in parallel (without unpacking 142k CSVs to disk), converts 120 Hz cm/deg CSVs to 50 Hz SI units (`float16 [47_334_592, 71]`), writes `bones_seed_129514_compact.pt`, and automatically verifies all three SHA-256 fingerprints against `results/bones_seed_129514_fingerprint.json`:

```bash
uv run scripts/prepare_bones_seed.py pack \
  --data-dir data/raw/bones_seed \
  --out data/library/bones_seed_129514_compact.pt \
  --workers 16
```

*(Already have a MimicNow `g1_50hz` directory with `states.npy` + `library.json`? Convert it in ~20 seconds without re-reading `g1.tar.gz`:)*

```bash
uv run scripts/prepare_bones_seed.py from-mimicnow \
  --mimicnow-store /path/to/g1_50hz \
  --out data/library/bones_seed_129514_compact.pt
```

To re-verify any existing compact `.pt` archive at any time:

```bash
uv run scripts/prepare_bones_seed.py verify \
  --bones-pt data/library/bones_seed_129514_compact.pt
```

### Compact `.pt` Schema and Reference Fingerprints

| Key | Shape / Type | Description |
| :--- | :--- | :--- |
| `ref` | `float16` `[47_334_592, 71]` | Contiguous 50 Hz reference frames: root position (3), root quaternion `wxyz` (4), actuated joint positions (29), root linear velocity (3), root angular velocity (3), and joint velocities (29). |
| `starts` | `int64` `[129_514]` | Starting frame offset of each clip in `ref`. |
| `lengths` | `int32` `[129_514]` | Frame length of each clip. |
| `names` | `list[str]` (length `129_514`) | Canonical motion names (mirrored twins carry the `_M` suffix). |

Reference digests in [results/bones_seed_129514_fingerprint.json](../results/bones_seed_129514_fingerprint.json):

- **Dataset catalog digest (`catalog_sha256`)**: `a507daa44611020df8e4e6e13ffdf4c93ca6ee41ecc714a48d471cda450c4ef1`
- **Runtime name-order digest (`motion_names_sha256`, `compact_json_v1`)**: `331eed692d9ff317f0e063a549717f01af8eabbc92613ed389b9774b595c7321`
- **Sorted `name\tlength` TSV digest (`sha256_sorted_name_length_tsv`)**: `6128daf19d403b954d85fada1fb519d52650524d553443a728a61b7e5d102c30`

At cache export and trainer startup, MimicDuo validates both clip count and `motion_names_sha256` across the motion catalog, offline prior sampling tables, and precomputed curriculum caches, failing immediately on any mismatch.

---

## 4. Offline Prior Sampling Tables (`PRIOR_TABLES`)

Before the first full-library screening pass, MimicDuo samples starting states from offline prior tables encoding 7 kinematic risky-moment classes (airborne intervals, large pelvis height swings, prolonged single-foot stance, body-on-floor poses, low pelvis, fast yaw turns, and deep initial penetration) and rare pelvis gravity/height postures. You can obtain `bones_seed_129514_prior_tables.pt` in either of two ways:

### Option A: Build Directly from `bones_seed_129514_compact.pt` (Self-Contained, ~3 s on 16 CPU Cores)

`scripts/build_prior_tables.py` computes all 7 risky-moment classes and rare-posture visit intervals directly from your compact `.pt` archive (works on both the canonical BONES-SEED 129,514 library and any custom G1 compact `.pt` library, with no external store required):

```bash
uv run scripts/build_prior_tables.py \
  --bones-pt data/library/bones_seed_129514_compact.pt \
  --out data/library/bones_seed_129514_prior_tables.pt
```

### Option B: Download Canonical Release Asset (~1 MB, Exact Paper Table)

For exact bit-for-bit reproduction of the canonical BONES-SEED 129,514 prior table used in the paper runs, download `bones_seed_129514_prior_tables.pt` directly from the [`v0.1.0` Release](https://github.com/mimicduo/MimicDuo/releases/tag/v0.1.0) and verify its checksum against `SHA256SUMS.txt`.

*(For ablations without offline prior sampling tables, pass `ALLOW_NO_PRIORS=1` to `configs/train.sh`.)*

---

## 5. Optional Memory-Mapped Cache

Training directly from `BONES_PT` and `PRIOR_TABLES` is functionally equivalent to using `MMAP_DIR`, while a memory-mapped cache avoids repeated `.pt` deserialization and curriculum clustering at process startup (reducing launch-to-first-iteration time from 9.20 s to 4.75 s on an RTX 5090):

```bash
uv run scripts/prepare_fast_cache.py \
  --bones-pt data/library/bones_seed_129514_compact.pt \
  --prior-tables data/library/bones_seed_129514_prior_tables.pt \
  --out-dir /dev/shm/mimicduo_bones_cache \
  --seeds 0,1,2
```

This creates the raw binary reference array, clip metadata with `motion_names_sha256`, a validated copy of the offline prior sampling tables (auto-discovered by `configs/train.sh`), and per-seed precomputed curriculum cluster caches, followed by a bit-exact verification check against the source `.pt` file.

---

## 6. Pre-Warming the Compilation Cache

Running with a cold Triton and TorchInductor cache incurs a one-time just-in-time compilation cost during startup and the first screening pass. Pre-warm the cache once per GPU architecture:

```bash
uv run scripts/warmup_cache.py \
  --bones-mmap-dir /dev/shm/mimicduo_bones_cache
```

Warmup and `configs/train.sh` share the same per-user default, `${XDG_CACHE_HOME:-$HOME/.cache}/mimicduo/triton`. To use another location, export `TRITON_CACHE_DIR` before running both.

---

## 7. Troubleshooting

| Symptom | Cause | Resolution |
| :--- | :--- | :--- |
| `HF_TOKEN` / HTTP 401 or 403 during `prepare_bones_seed.py download` | `bones-studio/seed` is a gated HuggingFace dataset. | Request and accept the license at `https://huggingface.co/datasets/bones-studio/seed` and export a valid `HF_TOKEN`. |
| Missing prior tables error at launch | `configs/train.sh` or `scripts/prepare_fast_cache.py` requires validated offline prior sampling tables by default. | Run `uv run scripts/build_prior_tables.py --bones-pt ... --out ...` (or download from the `v0.1.0` Release) and pass `PRIOR_TABLES` / `--prior-tables`. |
| `motion_names_sha256` mismatch error | Prior tables or curriculum caches were generated from a differently ordered motion catalog. | Rebuild prior tables and the memory-mapped cache from the same canonical `bones_seed_129514_compact.pt`. |
| `ImportError: mujoco_warp` during evaluation | Evaluation optional dependencies were not installed. | Run `uv sync --extra eval --extra data`. |
| `ImportError: motrixgrad` or missing backend wheel | Bundled wheels in `wheels/` were not installed into the active `.venv`. | Run `make build` or `uv pip install --find-links wheels motrixgrad==0.1.0 motrixgrad-g1-cu13==0.1.0`. |
| Elevated first-run startup or first-screening time | Unwarmed Triton or Inductor cache directory. | Run `uv run scripts/warmup_cache.py` once, using the same `TRITON_CACHE_DIR` (or the default) as training. |
