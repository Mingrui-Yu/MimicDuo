# MimicDuo

**可微物理与策略学习协同设计的分钟级通用人形机器人动作跟踪**

[English](README.md) | 中文

[![arXiv](https://img.shields.io/badge/arXiv-2612.45358-b31b1b.svg)](https://arxiv.org/abs/2612.45358)
[![Project Page](https://img.shields.io/badge/Project-Page-0D9488.svg)](https://mimicduo.github.io)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB.svg)](docs/INSTALL_AND_DATA.md)
[![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0-red.svg)](LICENSE)

[论文 (arXiv)](https://arxiv.org/abs/2612.45358) · [项目主页与交互式结果](https://mimicduo.github.io) · [安装与数据准备](docs/INSTALL_AND_DATA.md) · [训练说明](docs/TRAINING.md) · [评测说明](docs/EVALUATION.md) · [架构与系统设计](docs/ARCHITECTURE.md)

**多平台实现：** **NVIDIA CUDA（本仓库）** · [AMD ROCm（`MimicDuo-ROCm`）](https://github.com/mimicduo/MimicDuo-ROCm) · [Apple Silicon Metal（`MimicDuo-Metal`）](https://github.com/mimicduo/MimicDuo-Metal)

![单张 RTX 5090 上的分钟级收敛、综合性能与训练计算量](docs/assets/fig1_teaser_zh.png)

---

## 概述

在十万量级动作库上训练人形机器人全身跟踪策略时，“跟得准”与“不摔倒”处于不同的时间尺度：局部姿态误差出现时即可修正，而跌倒常由数秒前开始累积的偏航或步态相位漂移引发。短窗口可微仿真能在几十步内给出精确的解析梯度，却看不到长程漂移；学习型世界模型可以低成本筛查全库，但依赖近似动力学。

**MimicDuo** 不使用世界模型，而是让策略实际到达的状态（而不是梯度）跨越长时间，并将双视界策略学习与面向 Unitree G1 固定刚体拓扑的可微求解器 **MotrixGrad** 协同设计。

![同一可微物理引擎上的双视界训练闭环](docs/assets/fig2_loop_zh.png)

- **同一物理仿真中的双视界训练。**长视界上，确定性策略从片头前向执行完整动作，定位失稳并记录失稳前实际到达的状态与本体感知历史。短视界上，随机策略从这些失稳前状态分支，在不超过 0.48 秒的窗口内直接优化最大熵解析物理梯度，窗口之后的回报由 32 区间高斯软标签（HL-Gauss）分布式价值网络承接。
- **MotrixGrad 可微刚体求解器。**基于离散冲量平衡、稀疏 Newton–Cholesky 求解与隐式伴随求导，MotrixGrad 在 RTX 5090 上的前向吞吐量达到每秒 6.67 百万环境步（为 MuJoCo-Warp 的 5.2 倍），前反向引擎显存为 0.74 GiB，使全库前向筛查与短窗口反向传播能够共用一张消费级显卡（完整训练峰值显存 19.1 GiB）。
- **单卡分钟级全库跟踪质量。**在单张 RTX 5090 上训练，并在独立仿真器 MuJoCo-Warp 中启用身体自碰撞力（scON）评测 BONES-SEED 全部 **129,514** 条动作：单次训练约 **85 秒**时，与最快的世界模型基线 XMimic-v6 用时基本相同，回报、失败数、全局轨迹误差与自接触率已经领先；约 **15 分钟**后，三个随机种子在三套仿真器中按常规判据均为**零失败**，全局平均关节位置误差（MPJPE）比该基线低约 **30%**，并在未见动作库 LAFAN1 上取得最高零样本回报。

完整评测表格、交互式收敛曲线、消融分析与 Unitree G1 真机后空翻连续录像请访问[项目主页](https://mimicduo.github.io)。

---

## 快速开始

所有环境管理与脚本运行均通过 [`uv`](https://docs.astral.sh/uv/) 完成。

### 1. 安装依赖与校验预编译包

```bash
git clone https://github.com/mimicduo/MimicDuo.git
cd MimicDuo

# 核心训练环境（安装预编译 motrixgrad 与 motrixgrad-g1-cu13 二进制 wheel）
uv sync

# 可选：安装 MuJoCo-Warp 评测与 BONES-SEED 数据准备依赖
# （所有 extra 需写在同一条命令中；后续 `uv sync` 会移除未列出的 extra）
uv sync --extra eval --extra data

# 校验 MotrixGrad 二进制包（如使用本地构建包，请传入 MOTRIXGRAD_DIST=/path/to/wheels，
# 并随后执行 `export UV_NO_SYNC=1`，否则下一次 `uv run` 会恢复为内置包）
make build

# 运行单元测试
make test
```

### 2. 准备数据、离线先验采样表与可选内存映射缓存

从 HuggingFace（`bones-studio/seed`）构建标准 129,514 条 BONES-SEED 动作目录，并直接构造（或从 `v0.1.0` Release 下载）经过顺序指纹校验的离线先验采样表（完整步骤见 [docs/INSTALL_AND_DATA.md](docs/INSTALL_AND_DATA.md)）：

```bash
# 1. 下载并打包 129,514 条 BONES-SEED（需先安装步骤 1 中的 `data` extra 并配置 HF_TOKEN）
uv run scripts/prepare_bones_seed.py download --data-dir data/raw/bones_seed
uv run scripts/prepare_bones_seed.py pack \
  --data-dir data/raw/bones_seed \
  --out data/library/bones_seed_129514_compact.pt

# 2. 直接基于紧凑 .pt 构建离线先验表（CPU 约 3 秒；或直接从 v0.1.0 Release 下载）
uv run scripts/build_prior_tables.py \
  --bones-pt data/library/bones_seed_129514_compact.pt \
  --out data/library/bones_seed_129514_prior_tables.pt
```

如需降低进程启动与首轮筛查耗时，可额外导出内存映射缓存并预热 Triton 编译缓存：

```bash
uv run scripts/prepare_fast_cache.py \
  --bones-pt /path/to/bones_seed_129514_compact.pt \
  --prior-tables /path/to/bones_seed_129514_prior_tables.pt \
  --out-dir /dev/shm/mimicduo_bones_cache \
  --seeds 0,1,2

uv run scripts/warmup_cache.py \
  --bones-mmap-dir /dev/shm/mimicduo_bones_cache
```

### 3. 训练

内存映射缓存入口与直接读取紧凑 `.pt` 入口执行完全一致的单次训练配置：

```bash
# 方式 A：使用内存映射缓存（自动读取 MMAP_DIR 内的离线先验采样表）
MMAP_DIR=/dev/shm/mimicduo_bones_cache OUT_DIR=runs/mimicduo_s0 SEED=0 \
  bash configs/train.sh

# 方式 B：直接读取紧凑 .pt 与离线先验采样表
BONES_PT=/path/to/bones_seed_129514_compact.pt \
PRIOR_TABLES=/path/to/bones_seed_129514_prior_tables.pt \
OUT_DIR=runs/mimicduo_s0 SEED=0 \
  bash configs/train.sh
```

直接查看训练命令行参数：

```bash
uv run mimicduo-train --help
```

### 4. 评测

运行统一评测套件（129,514 条 BONES-SEED 动作上的 MuJoCo-Warp scON 与 scOFF、MotrixGrad 跨仿真器一致性、未见动作库 LAFAN1 与强外力推力扰动）：

```bash
BONES_PT=/path/to/bones_seed_129514_compact.pt \
CKPT=runs/mimicduo_s0/ckpt/ckpt_035000.pt \
OUT_DIR=eval_out/s0_35k \
LAFAN1_DIR=/path/to/lafan1_g1_csv_dir \
SAVE_PER_CLIP=1 RUN_LAFAN1=1 RUN_PUSH=1 \
  bash configs/eval.sh
```

`RUN_LAFAN1=1` 需要 LAFAN1 的 G1 CSV 文件，下载命令见 [docs/EVALUATION.md](docs/EVALUATION.md)。也可通过 `uv run scripts/...` 单独调用各项评测脚本（详见 [docs/EVALUATION.md](docs/EVALUATION.md)）。

---

## 仓库结构

```text
MimicDuo/
├── mimicduo/
│   ├── engine/         # 转发至预编译 motrixgrad / motrixgrad-g1-cu13 二进制包的薄适配层
│   ├── data/           # 紧凑 .pt 与内存映射动作加载器、目录指纹校验、确定性推力表
│   ├── nn/             # 对称块对角策略网络与 HL-Gauss 价值网络、NorMuon、EMA
│   ├── curriculum/     # 失败课程、增量全库筛查、持续状态流与离线先验采样
│   └── train/          # 参数配置、双视界 CUDA 计算图训练主循环、CLI（mimicduo-train）
├── assets/             # 供跨仿真器评测与单元测试使用的 Unitree G1 MJCF 模型
├── wheels/             # 内置预编译 motrixgrad 与 motrixgrad-g1-cu13 二进制 wheel 及 SHA256SUMS.txt
├── configs/            # 标准训练与评测启动脚本：train.sh 与 eval.sh
├── scripts/            # 数据准备、缓存预热、统一评测、跨仿真器对比与性能剖析脚本
├── results/            # 标准 129,514 条 BONES-SEED 动作库指纹文件
├── tests/              # 引擎正确性、伴随梯度、对称等价性与课程单元测试
└── docs/               # 开发者文档与论文配图
```

## 文档导航

| 文档 | 内容范围 |
| :--- | :--- |
| [docs/INSTALL_AND_DATA.md](docs/INSTALL_AND_DATA.md) | `uv` 环境安装、预编译包校验、BONES-SEED `.pt` 数据格式、目录指纹、离线先验采样表、内存映射缓存与预热。 |
| [docs/TRAINING.md](docs/TRAINING.md) | 标准单次训练配置：MotrixGrad 动力学、可部署策略观测与特权价值观测、两阶段短窗口调度、优化与筛查机制。 |
| [docs/EVALUATION.md](docs/EVALUATION.md) | 统一评测协议：MuJoCo-Warp scON/scOFF、MotrixGrad 跨仿真器一致性、LAFAN1 未见动作库、强推力扰动与 2,446 条高难子集。 |
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | 开发者代码地图、MotrixGrad 稀疏 Newton–Cholesky 与隐式伴随架构、双视界计算图闭环、对称块对角线性层与性能剖析入口。 |

---

## 引用

如果 MimicDuo 对您的研究有帮助，请引用：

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

## 许可协议

本仓库基于 **MIT + NO CLAUDE License (MITNC-1.0)** 发布，完整条款见 [LICENSE](LICENSE)。
