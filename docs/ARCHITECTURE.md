# Architecture and Systems Design

MimicDuo co-designs its differentiable physics engine (`MotrixGrad`) and two-horizon policy optimization loop so that full-library forward screening and short-window backpropagation share one consumer GPU within a fixed power envelope.

![Two-horizon training loop on MotrixGrad](assets/fig2_loop_en.png)

---

## 1. Codebase Map

| Path | Responsibility |
| :--- | :--- |
| `wheels/` | Bundled precompiled `motrixgrad` facade and `motrixgrad-g1-cu13` CUDA 13 SASS binary wheels (`sm_75`/`80`/`86`/`89`/`90`/`100`/`103`/`120`, verified by `wheels/SHA256SUMS.txt`). |
| `mimicduo/engine/` | Thin Python adapters forwarding to `motrixgrad.g1` for batched GPU simulation, fused task ops, and analytical capsule-clearance operators. |
| `mimicduo/data/` | Compact `.pt` and memory-mapped motion loaders with asynchronous pinned-memory host-to-device transfer, canonical catalog fingerprint checks, frame samplers, and stateless push tables. |
| `mimicduo/nn/` | Symmetry-structured policy and 32-bin HL-Gauss value networks, block-diagonal symmetric linear operators, NorMuon optimizer with input-layer whitening, and decreasing-coefficient EMA. |
| `mimicduo/curriculum/` | Offline prior sampling tables, incremental shard-based full-library screening, branch-state pool with Thompson sampling, continuing EMA state streams, and reset perturbation alignment. |
| `mimicduo/train/` | Typed training configuration, two-horizon CUDA-graph training loop with window switch recapture, durable checkpoint timing logs, and CLI (`mimicduo-train`). |
| `configs/` | Canonical launchers: `train.sh` and `eval.sh`. |
| `scripts/` | Prior table builder, fast cache exporter, Triton warmup, unified MuJoCo-Warp and MotrixGrad evaluators, cross-simulator audit, push robustness evaluator, and training microbenchmark (`bench_training.py`). |
| `tests/` | Unit tests for MotrixGrad forward/adjoint gradients, capsule-clearance derivatives, symmetry-block numerical equivalence, cache fingerprints, and curriculum behavior. |

---

## 2. MotrixGrad: Fixed-Topology Differentiable Rigid-Body Solver

> **Robot Topology Scope (Unitree G1 Only):** The bundled `MotrixGrad` engine (`motrixgrad-g1-cu13`) is specialized for the fixed 29-DoF Unitree G1 rigid-body topology; a general-topology version is not publicly available at this time. If you wish to migrate this framework to other robots, please contact us at https://www.motphys.com/en/contact/ or use the open-source [NablaEngine](https://github.com/sailab-ai/NablaEngine) differentiable physics engine.

Two-horizon training places two distinct workloads on the simulator: repeated forward-only sweeps across 129,514 motions, and memory-bounded forward-plus-backward unrolls over short windows. Because every parallel environment simulates the same Unitree G1 rigid-body topology, MotrixGrad exploits the fixed joint tree and constant matrix sparsity pattern:

- **Discrete impulse balance**: Fixing configuration geometry at the start of each 5 ms substep, MotrixGrad solves joint PD actuation (with torque saturation), joint limits, and ground-contact friction-pyramid impulses simultaneously in one nonlinear balance system with the end-of-step generalized velocity as unknown. For a locally fixed active set, the Jacobian is symmetric positive definite with fixed sparsity, enabling sparse Cholesky Newton steps and an exact piecewise-quadratic line search.
- **Implicit adjoint differentiation**: Instead of storing computation graphs across Newton iterations, the backward pass differentiates implicitly through the converged equilibrium via one sparse adjoint linear solve. Forward storage holds only active-set flags and minimal state for reconstruction, keeping backward memory independent of Newton iteration count.
- **GPU mapping**: Each simulation environment maps to one CUDA warp with fixed sparse lower-triangular mass-matrix storage, keeping per-environment workspaces compact (0.74 GiB total forward-plus-backward engine memory at 16,384 environments on an RTX 5090).

---

## 3. Two-Horizon CUDA-Graph Loop and Window Switch

The training runner executes in captured CUDA graphs to eliminate host launch overhead:

1. **Asynchronous startup**: Memory-mapped motion loading overlaps host-to-device transfer with model setup and precomputed curriculum cache loading (4.75 s from launch to first iteration with a warmed cache).
2. **Phase 1 (12-step window, 0.24 s)**: Captures closed-loop rollouts, adjoint backpropagation, NorMuon updates, and 2 value updates per iteration (about 14.5 ms per iteration on an RTX 5090).
3. **In-place recapture (iteration 2,300)**: Releases Phase-1 graphs and recaptures the 24-step window (0.48 s) with 3 value updates per iteration (about 26.2 ms per iteration), preserving optimizer and replay state.
4. **Incremental screening**: Periodically runs deterministic forward rollouts in a dedicated screening graph over one 25% shard of the library plus known failing and near-boundary clips (2.22 s for the first 25% pass; 6.95 s for a full 129,514-clip sweep), refreshing the branch-state pool for subsequent short windows.

---

## 4. Systems Co-Design Principles

Under a fixed single-GPU power budget (an RTX 5090 operates near 91% of its 575 W rated power during steady training with no thermal throttling), eliminating redundant arithmetic outperforms adding concurrency. Three principles guide the implementation:

1. **Symmetry throughout the compute path**: Left–right reflection equivariance decomposes each hidden linear layer orthogonally into uncoupled even and odd half-width blocks, roughly halving multiply-adds and memory traffic. The reflection-invariant value output head evaluates the even subspace alone, and NorMuon orthogonalization operates block-wise within each symmetric subspace. The block implementation matches dense layers within numerical tolerance (maximum post-update weight difference 4.44 × 10⁻⁵, value gradient cosine similarity 0.99998).
2. **Precision chosen by error accumulation**: Full-library screening executes autoregressive trajectories up to thousands of steps long where quantization errors accumulate and alter termination decisions; screening and policy rollouts therefore retain bfloat16 precision, while 8-bit floating point is restricted exclusively to gradient-free intermediate target-value forward passes.
3. **Incremental amortization of long-horizon costs**: Memory-mapped data loading, precomputed curriculum tables, shard-by-shard screening, and a pre-warmed compilation cache keep startup and screening overheads a small fraction of total wall-clock time.

---

## 5. Profiling

To benchmark per-component startup, screening, and per-iteration latency on your GPU:

```bash
uv run scripts/bench_training.py --help
```

Full component-level timing, power, and equivalence measurements are reported in Appendix B of the paper and on the [project page](https://mimicduo.github.io).
