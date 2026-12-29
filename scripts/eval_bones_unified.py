#!/usr/bin/env python3
"""Standalone MuJoCo-Warp Strict Deterministic Evaluator for MimicDuo Policies.

Evaluates deployable MimicDuo checkpoints (`FlashSACActor` + `FastRunningNorm`) on MuJoCo-Warp
(`50 Hz` control, `4 x 5 ms` implicitfast substeps, friction=1.0, zero reset noise, zero DR,
longest-first clip recycling) using ONLY `mujoco`, `mujoco_warp`, `warp`, `torch`, `numpy`,
`mimicduo`, and the bundled Unitree G1 evaluation scene (`assets/g1_eval/scene_g1_eval.xml`) —
with ZERO external framework dependencies.

Supports:
  - BONES-SEED 129,514 compact `.pt` (full library or deterministic length-stratified `--subset`)
  - LAFAN1 40-clip directory of 30 Hz `.csv` files (`--dataset lafan1 --motion-pt /path/to/lafan1`)
  - `scON` (`--self-collision-physics`, primary benchmark with live body-vs-body contact forces)
  - `scOFF` (default supplementary benchmark with zero-copy passive GPU self-contact probe)
  - Exact BeyondMimic reward (`r_max = 0.1`), standard & strict SO(3) (`> 57 deg, <= 10 steps`)
    success rates, 14-body local/global MPJPE, joint/orientation/velocity/acceleration errors,
    action smoothness, soft joint-limit violation, torque saturation, and per-clip JSON export.

Usage:
    # BONES-SEED 129,514 (scON — primary)
    uv run scripts/eval_bones_unified.py \
        --method mimicduo --ckpt runs/mimicduo_s0/ckpt/ckpt_035000.pt \
        --dataset bones_seed --motion-pt /path/to/bones_seed_129514_compact.pt \
        --policy-mode ema --num-envs 8192 --self-collision-physics --save-per-clip \
        --out eval_out/bones_seed_mjwarp_scON.json

    # LAFAN1 zero-shot (40 motions, scOFF)
    uv run scripts/eval_bones_unified.py \
        --method mimicduo --ckpt runs/mimicduo_s0/ckpt/ckpt_035000.pt \
        --dataset lafan1 --motion-pt /path/to/lafan1_csv_dir \
        --policy-mode ema --num-envs 40 \
        --out eval_out/ood_lafan1_mjwarp_scOFF.json
"""

from __future__ import annotations

import argparse
import csv
import gc
import glob
import inspect
import json
import math
import os
import sys
import tempfile
import time
from collections.abc import Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from mimicduo.data.motion import (
    DT as CONTROL_DT,
    G1_JOINT_NAMES,
    G1_NU as NUM_JOINTS,
    MAX_REWARD as MAX_STEP_REWARD,
    Q0_NP_F32,
    SCALE_AVEL as NM_SCALE_AVEL,
    SCALE_JVEL as NM_SCALE_JVEL,
)
from mimicduo.nn.fast_nets import FastRunningNorm
from mimicduo.nn.networks import FlashSACActor
from mimicduo.nn.pi_body import G1LocalPiBodyTorch

METHODS = ("mimicduo", "symsapo", "gsac")
DATASETS = ("bones_seed", "lafan1")

DEFAULT_EVAL_SCENE_XML = REPO_ROOT / "assets" / "g1_eval" / "scene_g1_eval.xml"
DEFAULT_EVAL_ROBOT_XML = REPO_ROOT / "assets" / "g1_eval" / "g1_eval.xml"

# Strict orientation error threshold: 57 deg (0.99483767 rad), <= 10 steps (0.2 s)
STRICT_ORI_RAD = math.radians(57.0)
STRICT_ORI_MAX_BAD_STEPS = 10

# Exact Unitree G1 29-DoF motor parameters (matches assets/g1_eval/g1_eval.xml)
_ARMATURE_5020 = 0.003609725
_ARMATURE_7520_14 = 0.010177520
_ARMATURE_7520_22 = 0.025101925
_ARMATURE_4010 = 0.00425
_NATURAL_FREQ = 10.0 * 2.0 * 3.1415926535
_DAMPING_RATIO = 2.0


def _kp(armature: float) -> float:
    return armature * _NATURAL_FREQ**2


def _kd(armature: float) -> float:
    return 2.0 * _DAMPING_RATIO * armature * _NATURAL_FREQ


_M5020 = (25.0, 37.0, _ARMATURE_5020)
_M4010 = (5.0, 22.0, _ARMATURE_4010)
_JOINT_MOTORS: dict[str, tuple[float, float, float]] = {
    "hip_pitch": (88.0, 32.0, _ARMATURE_7520_14),
    "hip_roll": (139.0, 20.0, _ARMATURE_7520_22),
    "hip_yaw": (88.0, 32.0, _ARMATURE_7520_14),
    "knee": (139.0, 20.0, _ARMATURE_7520_22),
    "ankle_pitch": (50.0, 37.0, 2.0 * _ARMATURE_5020),
    "ankle_roll": (50.0, 37.0, 2.0 * _ARMATURE_5020),
    "waist_yaw": (88.0, 32.0, _ARMATURE_7520_14),
    "waist_roll": (50.0, 37.0, 2.0 * _ARMATURE_5020),
    "waist_pitch": (50.0, 37.0, 2.0 * _ARMATURE_5020),
    "shoulder_pitch": _M5020,
    "shoulder_roll": _M5020,
    "shoulder_yaw": _M5020,
    "elbow": _M5020,
    "wrist_roll": _M5020,
    "wrist_pitch": _M4010,
    "wrist_yaw": _M4010,
}

TRACKED_BODIES: tuple[str, ...] = (
    "pelvis",
    "left_hip_roll_link",
    "left_knee_link",
    "left_ankle_roll_link",
    "right_hip_roll_link",
    "right_knee_link",
    "right_ankle_roll_link",
    "torso_link",
    "left_shoulder_roll_link",
    "left_elbow_link",
    "left_wrist_yaw_link",
    "right_shoulder_roll_link",
    "right_elbow_link",
    "right_wrist_yaw_link",
)
NM_TORSO_TRACKED_IDX = TRACKED_BODIES.index("torso_link")  # 7

COLLISION_GEOM_NAMES: tuple[str, ...] = tuple(
    f"{body}_collision" if count == 1 else f"{body}_collision_{index}"
    for body, count in (
        ("pelvis_contour_link", 1),
        ("left_hip_pitch_link", 1),
        ("left_hip_roll_link", 1),
        ("left_hip_yaw_link", 1),
        ("left_knee_link", 1),
        ("left_ankle_pitch_link", 1),
        ("left_ankle_roll_link", 4),
        ("right_hip_pitch_link", 1),
        ("right_hip_roll_link", 1),
        ("right_hip_yaw_link", 1),
        ("right_knee_link", 1),
        ("right_ankle_pitch_link", 1),
        ("right_ankle_roll_link", 4),
        ("torso_link", 1),
        ("logo_link", 1),
        ("head_link", 1),
        ("left_shoulder_pitch_link", 1),
        ("left_shoulder_roll_link", 1),
        ("left_shoulder_yaw_link", 1),
        ("left_elbow_link", 1),
        ("left_wrist_roll_link", 1),
        ("left_wrist_pitch_link", 1),
        ("left_wrist_yaw_link", 1),
        ("right_shoulder_pitch_link", 1),
        ("right_shoulder_roll_link", 1),
        ("right_shoulder_yaw_link", 1),
        ("right_elbow_link", 1),
        ("right_wrist_roll_link", 1),
        ("right_wrist_pitch_link", 1),
        ("right_wrist_yaw_link", 1),
    )
    for index in range(1, count + 1)
)


def motor_of(joint_name: str) -> tuple[float, float, float]:
    key = joint_name.replace("left_", "").replace("right_", "").replace("_joint", "")
    return _JOINT_MOTORS[key]


def action_scale(joint_name: str) -> float:
    effort, _, armature = motor_of(joint_name)
    return 0.25 * effort / _kp(armature)


# ============================================================================
# Standalone Batched Tensor Geometry (wxyz Quaternions, Exact Parity)
# ============================================================================


def quat_to_mat(q: torch.Tensor) -> torch.Tensor:
    q = F.normalize(q, dim=-1)
    w, x, y, z = q.unbind(-1)
    return torch.stack(
        (
            1.0 - 2.0 * (y * y + z * z),
            2.0 * (x * y - w * z),
            2.0 * (x * z + w * y),
            2.0 * (x * y + w * z),
            1.0 - 2.0 * (x * x + z * z),
            2.0 * (y * z - w * x),
            2.0 * (x * z - w * y),
            2.0 * (y * z + w * x),
            1.0 - 2.0 * (x * x + y * y),
        ),
        dim=-1,
    ).reshape(q.shape[:-1] + (3, 3))


def mat_to_quat(m: torch.Tensor) -> torch.Tensor:
    m00, m01, m02 = m[..., 0, 0], m[..., 0, 1], m[..., 0, 2]
    m10, m11, m12 = m[..., 1, 0], m[..., 1, 1], m[..., 1, 2]
    m20, m21, m22 = m[..., 2, 0], m[..., 2, 1], m[..., 2, 2]
    qw = torch.sqrt(torch.clamp(1.0 + m00 + m11 + m22, min=1e-10)) * 0.5
    qx = torch.sqrt(torch.clamp(1.0 + m00 - m11 - m22, min=1e-10)) * 0.5
    qy = torch.sqrt(torch.clamp(1.0 - m00 + m11 - m22, min=1e-10)) * 0.5
    qz = torch.sqrt(torch.clamp(1.0 - m00 - m11 + m22, min=1e-10)) * 0.5
    candidates = torch.stack(
        (
            torch.stack((qw, (m21 - m12) / (4.0 * qw), (m02 - m20) / (4.0 * qw), (m10 - m01) / (4.0 * qw)), -1),
            torch.stack(((m21 - m12) / (4.0 * qx), qx, (m01 + m10) / (4.0 * qx), (m02 + m20) / (4.0 * qx)), -1),
            torch.stack(((m02 - m20) / (4.0 * qy), (m01 + m10) / (4.0 * qy), qy, (m12 + m21) / (4.0 * qy)), -1),
            torch.stack(((m10 - m01) / (4.0 * qz), (m02 + m20) / (4.0 * qz), (m12 + m21) / (4.0 * qz), qz), -1),
        ),
        dim=-2,
    )
    indices = torch.stack((qw, qx, qy, qz), -1).argmax(-1)
    q = torch.gather(candidates, -2, indices[..., None, None].expand(indices.shape + (1, 4))).squeeze(-2)
    q = F.normalize(q, dim=-1)
    return q * torch.where(q[..., :1] < 0, -1.0, 1.0)


def axis_angle_to_mat(axis: torch.Tensor, angle: torch.Tensor) -> torch.Tensor:
    x, y, z = axis.unbind(-1)
    cos, sin = torch.cos(angle), torch.sin(angle)
    c1 = 1.0 - cos
    return torch.stack(
        (
            cos + x * x * c1,
            x * y * c1 - z * sin,
            x * z * c1 + y * sin,
            y * x * c1 + z * sin,
            cos + y * y * c1,
            y * z * c1 - x * sin,
            z * x * c1 - y * sin,
            z * y * c1 + x * sin,
            cos + z * z * c1,
        ),
        dim=-1,
    ).reshape(angle.shape + (3, 3))


def matmul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return (a.unsqueeze(-1) * b.unsqueeze(-3)).sum(-2)


def matvec(m: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    return (m * v.unsqueeze(-2)).sum(-1)


def _yaw_mat_exact(R: torch.Tensor) -> torch.Tensor:
    fx, fy = R[..., 0, 0], R[..., 1, 0]
    n = torch.sqrt(fx * fx + fy * fy + 1e-9)
    c, s = fx / n, fy / n
    z, one = torch.zeros_like(c), torch.ones_like(c)
    return torch.stack((c, -s, z, s, c, z, z, z, one), dim=-1).reshape(R.shape[:-2] + (3, 3))


def _mat_to_6d_colmajor(R: torch.Tensor) -> torch.Tensor:
    return torch.cat((R[..., :, 0], R[..., :, 1]), dim=-1)


def _rot_angle(Ra: torch.Tensor, Rb: torch.Tensor) -> torch.Tensor:
    tr = (Ra * Rb).sum(dim=(-1, -2))
    cos = torch.clamp((tr - 1.0) * 0.5, -1.0 + 1e-6, 1.0 - 1e-6)
    return torch.acos(cos)


def rot_angle_sq(Ra: torch.Tensor, Rb: torch.Tensor) -> torch.Tensor:
    return _rot_angle(Ra, Rb) ** 2


def _compute_tilt_ori6d_colmajor(R_robot: torch.Tensor, R_ref: torch.Tensor) -> torch.Tensor:
    R_tilt = matmul(_yaw_mat_exact(R_robot).transpose(-1, -2), R_robot)
    R_ref_tilt = matmul(_yaw_mat_exact(R_ref).transpose(-1, -2), R_ref)
    return _mat_to_6d_colmajor(matmul(R_tilt.transpose(-1, -2), R_ref_tilt))


def quat_slerp(first: torch.Tensor, second: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    dot = (first * second).sum(-1, keepdim=True)
    second = torch.where(dot < 0, -second, second)
    dot = dot.abs().clamp(max=1.0)
    theta = torch.acos(dot)
    sin = torch.sin(theta)
    t = t[..., None]
    w0 = torch.where(sin < 1e-6, 1.0 - t, torch.sin((1.0 - t) * theta) / (sin + 1e-12))
    w1 = torch.where(sin < 1e-6, t, torch.sin(t * theta) / (sin + 1e-12))
    return F.normalize(w0 * first + w1 * second, dim=-1)


def so3_log(rotation: torch.Tensor) -> torch.Tensor:
    q = mat_to_quat(rotation)
    q = q * torch.where(q[..., :1] < 0, -1.0, 1.0)
    vec = q[..., 1:]
    sin_half = torch.linalg.norm(vec, dim=-1, keepdim=True)
    half = torch.atan2(sin_half, q[..., :1])
    scale = torch.where(
        sin_half < 1e-6,
        2.0 / torch.clamp(q[..., :1], min=1e-6),
        2.0 * half / (sin_half + 1e-12),
    )
    return vec * scale


# ============================================================================
# Standalone G1 Forward Kinematics, Motion Library, & BeyondMimic MDP
# ============================================================================


class G1KinematicsTorch:
    """Exact PyTorch forward kinematics parsed directly from `assets/g1_eval/g1_eval.xml`."""

    def __init__(self, mjcf_path: str | Path, device: str | torch.device):
        import mujoco

        model = mujoco.MjModel.from_xml_path(str(mjcf_path))
        self.device = torch.device(device)
        jname_to_idx = {name: i for i, name in enumerate(G1_JOINT_NAMES)}
        bodies: list[str] = []
        parent: list[int] = []
        joint_idx: list[int] = []
        axes, off_p, off_r = [], [], []
        mj_to_local: dict[int, int] = {}
        for body_id in range(1, model.nbody):
            if model.body_jntnum[body_id] == 0:
                continue
            name = model.body(body_id).name
            jnt_id = int(model.body_jntadr[body_id])
            mj_to_local[body_id] = len(bodies)
            bodies.append(name)
            if model.jnt_type[jnt_id] == mujoco.mjtJoint.mjJNT_FREE:
                parent.append(-1)
                joint_idx.append(-1)
            else:
                pid = int(model.body_parentid[body_id])
                if pid not in mj_to_local:
                    raise RuntimeError(f"Fixed parent chain for {name}")
                parent.append(mj_to_local[pid])
                joint_idx.append(jname_to_idx[model.joint(jnt_id).name])
            axes.append(model.jnt_axis[jnt_id].tolist())
            off_p.append(model.body_pos[body_id].tolist())
            off_r.append(model.body_quat[body_id].tolist())

        self.body_names = bodies
        self.parent = parent
        self.joint_idx = joint_idx
        self.axes = torch.tensor(axes, dtype=torch.float32, device=self.device)
        self.off_p = torch.tensor(off_p, dtype=torch.float32, device=self.device)
        self.off_R = quat_to_mat(torch.tensor(off_r, dtype=torch.float32, device=self.device))
        self.tracked_idx = [bodies.index(name) for name in TRACKED_BODIES]
        self.num_bodies = len(bodies)

        lo = [0.0] * NUM_JOINTS
        hi = [0.0] * NUM_JOINTS
        for jnt_id in range(model.njnt):
            name = model.joint(jnt_id).name
            if name in jname_to_idx:
                idx = jname_to_idx[name]
                lo[idx] = float(model.jnt_range[jnt_id][0])
                hi[idx] = float(model.jnt_range[jnt_id][1])
        self.q_lo = torch.tensor(lo, dtype=torch.float32, device=self.device)
        self.q_hi = torch.tensor(hi, dtype=torch.float32, device=self.device)

    def forward(
        self,
        p: torch.Tensor,
        R: torch.Tensor,
        v: torch.Tensor,
        w: torch.Tensor,
        q: torch.Tensor,
        qd: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        positions = [p]
        rotations = [R]
        lin_vels = [v]
        ang_vels = [w]
        for idx in range(1, self.num_bodies):
            pidx = self.parent[idx]
            jidx = self.joint_idx[idx]
            pR = rotations[pidx]
            pos = positions[pidx] + matvec(pR, self.off_p[idx])
            offR = matmul(pR, self.off_R[idx])
            rot = matmul(offR, axis_angle_to_mat(self.axes[idx], q[..., jidx]))
            axis_w = matvec(offR, self.axes[idx])
            ang = ang_vels[pidx] + axis_w * qd[..., jidx : jidx + 1]
            lin = lin_vels[pidx] + torch.cross(ang_vels[pidx], pos - positions[pidx], dim=-1)
            positions.append(pos)
            rotations.append(rot)
            lin_vels.append(lin)
            ang_vels.append(ang)
        return (
            torch.stack([positions[i] for i in self.tracked_idx], -2),
            torch.stack([rotations[i] for i in self.tracked_idx], -3),
            torch.stack([lin_vels[i] for i in self.tracked_idx], -2),
            torch.stack([ang_vels[i] for i in self.tracked_idx], -2),
        )


def _load_lafan_csv(path: str) -> torch.Tensor:
    rows: list[list[float]] = []
    with open(path, encoding="utf-8", newline="") as fh:
        for row in csv.reader(fh):
            if not row or row[0].strip().startswith("#"):
                continue
            rows.append([float(x) for x in row])
    return torch.tensor(rows, dtype=torch.float32)


def _gradient_fd(x: torch.Tensor, dt: float) -> torch.Tensor:
    g = torch.zeros_like(x)
    g[1:-1] = (x[2:] - x[:-2]) / (2.0 * dt)
    g[0] = (x[1] - x[0]) / dt
    g[-1] = (x[-1] - x[-2]) / dt
    return g


class StandaloneMotionLib:
    """Self-contained GPU motion library supporting compact `.pt` archives and 30 Hz LAFAN1 CSVs."""

    def __init__(
        self,
        files: Sequence[str],
        kin: G1KinematicsTorch,
        device: str | torch.device,
        src_fps: float = 30.0,
    ):
        if not files:
            raise ValueError("StandaloneMotionLib requires at least one motion file")
        self.device = torch.device(device)
        self.kin = kin
        self.compact = len(files) == 1 and str(files[0]).endswith(".pt")
        if self.compact:
            pack = torch.load(files[0], map_location="cpu", weights_only=True)
            ref = pack["ref"]
            names = list(pack["names"])
            starts = [int(x) for x in pack["starts"]]
            lengths = [int(x) for x in pack["lengths"]]
            if ref.ndim != 2 or ref.shape[1] != 71:
                raise ValueError(f"{files[0]}: expected (N, 71) ref tensor, got {tuple(ref.shape)}")
            self._ref = ref.to(self.device)
            self.names = names
            self.clip_start = torch.tensor(starts, dtype=torch.long, device=self.device)
            self.clip_len = torch.tensor(lengths, dtype=torch.long, device=self.device)
            self.clip_end = self.clip_start + self.clip_len - 1
            self.num_frames = int(ref.shape[0])
            self._body_p = self._body_R = self._body_v = self._body_w = None
        else:
            self.names = [Path(f).stem for f in files]
            chunks: list[torch.Tensor] = []
            starts_l: list[int] = []
            lengths_l: list[int] = []
            cursor = 0
            for f in files:
                raw = _load_lafan_csv(f)
                if raw.shape[0] < 2 or raw.shape[1] != 36:
                    raise ValueError(f"{f}: expected >=2 rows x 36 cols, got {tuple(raw.shape)}")
                pos_in, q_xyzw, j_in = raw[:, :3], raw[:, 3:7], raw[:, 7:36]
                quat_in = torch.cat((q_xyzw[:, 3:4], q_xyzw[:, :3]), dim=-1)
                src_n = raw.shape[0]
                duration = (src_n - 1) / float(src_fps)
                n_out = math.floor(duration / CONTROL_DT) + 1
                sample = torch.arange(n_out, dtype=torch.float32) * CONTROL_DT * float(src_fps)
                lo = torch.clamp(sample.floor().long(), max=src_n - 2)
                al = (sample - lo.float()).clamp(0.0, 1.0)
                p = pos_in[lo] * (1.0 - al[:, None]) + pos_in[lo + 1] * al[:, None]
                q = j_in[lo] * (1.0 - al[:, None]) + j_in[lo + 1] * al[:, None]
                quat = quat_slerp(quat_in[lo], quat_in[lo + 1], al)
                R = quat_to_mat(quat)
                v = _gradient_fd(p, CONTROL_DT)
                qd = _gradient_fd(q, CONTROL_DT)
                w = torch.zeros_like(p)
                w[1:-1] = so3_log(R[2:] @ R[:-2].transpose(-1, -2)) / (2.0 * CONTROL_DT)
                w[0] = so3_log(R[1] @ R[0].transpose(-1, -2)) / CONTROL_DT
                w[-1] = so3_log(R[-1] @ R[-2].transpose(-1, -2)) / CONTROL_DT
                chunks.append(torch.cat((p, quat, q, v, w, qd), dim=-1))
                starts_l.append(cursor)
                lengths_l.append(n_out)
                cursor += n_out
            self._ref = torch.cat(chunks, dim=0).to(self.device)
            self.clip_start = torch.tensor(starts_l, dtype=torch.long, device=self.device)
            self.clip_len = torch.tensor(lengths_l, dtype=torch.long, device=self.device)
            self.clip_end = self.clip_start + self.clip_len - 1
            self.num_frames = cursor
            with torch.no_grad():
                bp, bR, bv, bw = [], [], [], []
                for s in range(0, self.num_frames, 65536):
                    e = min(s + 65536, self.num_frames)
                    r = self._ref[s:e].float()
                    o = kin.forward(r[:, :3], quat_to_mat(r[:, 3:7]), r[:, 36:39], r[:, 39:42], r[:, 7:36], r[:, 42:71])
                    bp.append(o[0]); bR.append(o[1]); bv.append(o[2]); bw.append(o[3])
                self._body_p = torch.cat(bp, dim=0)
                self._body_R = torch.cat(bR, dim=0)
                self._body_v = torch.cat(bv, dim=0)
                self._body_w = torch.cat(bw, dim=0)

        clips = torch.arange(len(self.names), dtype=torch.long, device=self.device)
        self.clip_id = torch.repeat_interleave(clips, self.clip_len)

    def ref_state(
        self, frames: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        r = self._ref[frames].float()
        return r[..., 0:3], quat_to_mat(r[..., 3:7]), r[..., 36:39], r[..., 39:42], r[..., 7:36], r[..., 42:71]

    def body_state(
        self, frames: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if not self.compact and self._body_p is not None:
            return (
                self._body_p[frames],
                self._body_R[frames],
                self._body_v[frames],
                self._body_w[frames],
            )
        r = self._ref[frames].float()
        return self.kin.forward(
            r[..., 0:3], quat_to_mat(r[..., 3:7]), r[..., 36:39], r[..., 39:42], r[..., 7:36], r[..., 42:71]
        )


@dataclass
class BeyondMimicRewardCfg:
    body_pos_std: float = 0.3
    body_ori_std: float = 0.4
    body_linvel_std: float = 1.0
    body_angvel_std: float = 3.14
    root_pos_std: float = 0.3
    root_ori_std: float = 0.4
    w_action_rate: float = -0.1
    w_joint_limit: float = -2.0
    soft_limit_factor: float = 0.9
    term_height: float = 0.25
    term_tilt: float = 0.8


class BeyondMimicMDP:
    """Exact paper-aligned BeyondMimic tracking reward & hard termination."""

    def __init__(self, kin: G1KinematicsTorch, motion: StandaloneMotionLib, default_q: torch.Tensor):
        self.kin = kin
        self.motion = motion
        self.cfg = BeyondMimicRewardCfg()
        self.default_q = default_q
        mid = 0.5 * (kin.q_lo + kin.q_hi)
        half = 0.5 * (kin.q_hi - kin.q_lo)
        self.soft_lo = mid - half * self.cfg.soft_limit_factor
        self.soft_hi = mid + half * self.cfg.soft_limit_factor

    def reward(
        self,
        state: tuple[torch.Tensor, ...],
        frames: torch.Tensor,
        action: torch.Tensor,
        a_prev: torch.Tensor,
        *,
        body_state_sim: tuple[torch.Tensor, ...] | None = None,
        body_state_ref: tuple[torch.Tensor, ...] | None = None,
    ) -> torch.Tensor:
        cfg = self.cfg
        p, R, v, w, q, qd = state
        body_p, body_R, body_v, body_w = (
            body_state_sim if body_state_sim is not None else self.kin.forward(p, R, v, w, q, qd)
        )
        ref_p, ref_R = self.motion.ref_state(frames)[:2]
        rb_p, rb_R, rb_v, rb_w = (
            body_state_ref if body_state_ref is not None else self.motion.body_state(frames)
        )
        delta_R = _yaw_mat_exact(matmul(R, ref_R.transpose(-1, -2)))
        anchor = torch.cat((p[..., :2], ref_p[..., 2:3]), dim=-1)
        rb_p_re = anchor.unsqueeze(-2) + matvec(delta_R.unsqueeze(-3), rb_p - ref_p.unsqueeze(-2))
        rb_R_re = matmul(delta_R.unsqueeze(-3), rb_R)

        e_pos = ((rb_p_re - body_p) ** 2).sum(-1).mean(-1)
        e_ori = rot_angle_sq(rb_R_re, body_R).mean(-1)
        e_lv = ((rb_v - body_v) ** 2).sum(-1).mean(-1)
        e_av = ((rb_w - body_w) ** 2).sum(-1).mean(-1)
        e_rp = ((ref_p - p) ** 2).sum(-1)
        e_ro = rot_angle_sq(ref_R, R)

        tracking = (
            torch.exp(-e_pos / (cfg.body_pos_std**2))
            + torch.exp(-e_ori / (cfg.body_ori_std**2))
            + torch.exp(-e_lv / (cfg.body_linvel_std**2))
            + torch.exp(-e_av / (cfg.body_angvel_std**2))
            + 0.5 * torch.exp(-e_rp / (cfg.root_pos_std**2))
            + 0.5 * torch.exp(-e_ro / (cfg.root_ori_std**2))
        )
        act_rate = ((action - a_prev) ** 2).sum(-1)
        jlim = (torch.relu(q - self.soft_hi) + torch.relu(self.soft_lo - q)).sum(-1)
        return (tracking + cfg.w_action_rate * act_rate + cfg.w_joint_limit * jlim) * CONTROL_DT

    def termination(self, state: tuple[torch.Tensor, ...], frames: torch.Tensor) -> torch.Tensor:
        p, R = state[0], state[1]
        ref_p, ref_R = self.motion.ref_state(frames)[:2]
        err_h = (ref_p[..., 2] - p[..., 2]).abs()
        err_t = (ref_R[..., 2, 2] - R[..., 2, 2]).abs()
        return (err_h > self.cfg.term_height) | (err_t > self.cfg.term_tilt)


# ============================================================================
# Zero-Sync GPU Self-Contact Detection (MJWarp Passive Probe + Live Buffer)
# ============================================================================

_SC_BIT_WORDS = 20  # 20 * 32 = 640 >= 579 robot-vs-robot filtered geom pairs
_WARP_SC_KERNELS: dict[str, Any] = {}


def _get_sc_warp_kernels():
    if _WARP_SC_KERNELS:
        return _WARP_SC_KERNELS["mark"], _WARP_SC_KERNELS["reduce"]

    import warp as wp

    @wp.kernel
    def _sc_mark_pairs_kernel(
        nacon: wp.array(dtype=int),
        worldid: wp.array(dtype=int),
        geom: wp.array(dtype=wp.vec2i),
        dist: wp.array(dtype=float),
        pair_lut: wp.array2d(dtype=wp.int16),
        pair_bits: wp.array2d(dtype=wp.uint32),
        world_offset: int,
        n_valid: int,
        naconmax: int,
    ):
        tid = wp.tid()
        n = wp.min(nacon[0], naconmax)
        if tid >= n:
            return
        if dist[tid] >= 0.0:
            return
        w = worldid[tid]
        if w < 0 or w >= n_valid:
            return
        g = geom[tid]
        g1 = g[0]
        g2 = g[1]
        pidx = int(pair_lut[g1, g2])
        if pidx >= 0:
            word = pidx >> 5
            bit = wp.uint32(1) << wp.uint32(pidx & 31)
            wp.atomic_or(pair_bits, world_offset + w, word, bit)

    @wp.kernel
    def _sc_reduce_and_clear_kernel(
        pair_bits: wp.array2d(dtype=wp.uint32),
        out_pairs: wp.array(dtype=wp.int32),
        out_has: wp.array(dtype=wp.uint8),
        num_words: int,
    ):
        w = wp.tid()
        total = wp.int32(0)
        for k in range(num_words):
            v = pair_bits[w, k]
            if v != wp.uint32(0):
                x = v
                x = x - ((x >> wp.uint32(1)) & wp.uint32(0x55555555))
                x = (x & wp.uint32(0x33333333)) + ((x >> wp.uint32(2)) & wp.uint32(0x33333333))
                x = ((x + (x >> wp.uint32(4))) & wp.uint32(0x0F0F0F0F)) * wp.uint32(0x01010101)
                total = total + wp.int32(x >> wp.uint32(24))
                pair_bits[w, k] = wp.uint32(0)
        out_pairs[w] = total
        out_has[w] = wp.uint8(1) if total > wp.int32(0) else wp.uint8(0)

    _WARP_SC_KERNELS["mark"] = _sc_mark_pairs_kernel
    _WARP_SC_KERNELS["reduce"] = _sc_reduce_and_clear_kernel
    return _sc_mark_pairs_kernel, _sc_reduce_and_clear_kernel


class MJWarpSelfContactDetector:
    """Zero-sync GPU robot-vs-robot self-contact detector over MuJoCo-Warp live geometry."""

    def __init__(
        self,
        dw_live: Any,
        scene_xml_path: str | Path,
        num_envs: int,
        device: torch.device,
        *,
        live_physics: bool = False,
        chunk_size: int = 4096,
        probe_nconmax: int = 24,
    ):
        import mujoco
        import mujoco_warp as mjw
        import warp as wp

        wp.init()
        self._mjw = mjw
        self._wp = wp
        self._dw_live = dw_live
        self.num_envs = int(num_envs)
        self.device = device
        self.live_physics = bool(live_physics)
        self.wp_device = wp.device_from_torch(device)
        self._mark_kernel, self._reduce_kernel = _get_sc_warp_kernels()

        spec = mujoco.MjSpec.from_file(str(scene_xml_path))
        for g in spec.geoms:
            if g.name == "floor":
                g.contype = 0
                g.conaffinity = 0
            elif g.contype == 1:
                g.conaffinity = 1
        self.m_sc_cpu = spec.compile()
        with wp.ScopedDevice(self.wp_device):
            self.mw_sc = mjw.put_model(self.m_sc_cpu)

        ngeom = int(self.m_sc_cpu.ngeom)
        pf = self.mw_sc.nxn_geom_pair_filtered.numpy()
        lut_np = np.full((ngeom, ngeom), -1, dtype=np.int16)
        valid_pairs = 0
        for g1, g2 in pf:
            b1 = int(self.m_sc_cpu.geom_bodyid[g1])
            b2 = int(self.m_sc_cpu.geom_bodyid[g2])
            if b1 == 0 or b2 == 0 or b1 == b2:
                continue
            lut_np[g1, g2] = valid_pairs
            lut_np[g2, g1] = valid_pairs
            valid_pairs += 1
        self.num_valid_pairs = valid_pairs
        self.num_words = (valid_pairs + 31) // 32
        assert self.num_words <= _SC_BIT_WORDS, f"num_words={self.num_words} exceeds {_SC_BIT_WORDS}"
        self.pair_lut = wp.array(lut_np, dtype=wp.int16, device=self.wp_device)

        self.pair_bits = wp.zeros((self.num_envs, self.num_words), dtype=wp.uint32, device=self.wp_device)
        self._pairs_wp = wp.zeros((self.num_envs,), dtype=wp.int32, device=self.wp_device)
        self._has_wp = wp.zeros((self.num_envs,), dtype=wp.uint8, device=self.wp_device)
        self.pairs_t = wp.to_torch(self._pairs_wp)
        self.has_t = wp.to_torch(self._has_wp).view(torch.bool)

        self.chunk_size = min(self.num_envs, int(chunk_size))
        self.dw_sc: Any = None
        self.ctx_sc: Any = None
        self._collision_has_ctx = "ctx" in inspect.signature(mjw.collision).parameters
        if not self.live_physics:
            prepare_ctx = getattr(mjw, "prepare_collision_context", None)
            with wp.ScopedDevice(self.wp_device):
                self.dw_sc = mjw.make_data(
                    self.m_sc_cpu,
                    nworld=self.chunk_size,
                    nconmax=int(probe_nconmax),
                    njmax=1,
                )
                if prepare_ctx is not None and self._collision_has_ctx:
                    self.ctx_sc = prepare_ctx(self.mw_sc, self.dw_sc)

    def detect(self) -> None:
        wp = self._wp
        mjw = self._mjw
        dw_live = self._dw_live
        stream = wp.stream_from_torch(torch.cuda.current_stream(self.device))
        with wp.ScopedStream(stream):
            if self.live_physics:
                wp.launch(
                    self._mark_kernel,
                    dim=int(dw_live.naconmax),
                    inputs=[
                        dw_live.nacon,
                        dw_live.contact.worldid,
                        dw_live.contact.geom,
                        dw_live.contact.dist,
                        self.pair_lut,
                        self.pair_bits,
                        0,
                        self.num_envs,
                        int(dw_live.naconmax),
                    ],
                    device=self.wp_device,
                )
            else:
                assert self.dw_sc is not None
                C = self.chunk_size
                for s in range(0, self.num_envs, C):
                    e = min(s + C, self.num_envs)
                    nw = e - s
                    self.dw_sc.nworld = nw
                    self.dw_sc.geom_xpos = dw_live.geom_xpos[s:e]
                    if hasattr(dw_live, "geom_xquat") and hasattr(self.dw_sc, "geom_xquat"):
                        self.dw_sc.geom_xquat = dw_live.geom_xquat[s:e]
                    if hasattr(dw_live, "geom_xmat") and hasattr(self.dw_sc, "geom_xmat"):
                        self.dw_sc.geom_xmat = dw_live.geom_xmat[s:e]
                    if hasattr(dw_live, "body_awake") and hasattr(self.dw_sc, "body_awake"):
                        self.dw_sc.body_awake = dw_live.body_awake[s:e]
                    if self.ctx_sc is not None and self._collision_has_ctx:
                        mjw.collision(self.mw_sc, self.dw_sc, ctx=self.ctx_sc, sort_contacts=False)
                    else:
                        mjw.collision(self.mw_sc, self.dw_sc)
                    wp.launch(
                        self._mark_kernel,
                        dim=int(self.dw_sc.naconmax),
                        inputs=[
                            self.dw_sc.nacon,
                            self.dw_sc.contact.worldid,
                            self.dw_sc.contact.geom,
                            self.dw_sc.contact.dist,
                            self.pair_lut,
                            self.pair_bits,
                            s,
                            nw,
                            int(self.dw_sc.naconmax),
                        ],
                        device=self.wp_device,
                    )
                self.dw_sc.nworld = C

            wp.launch(
                self._reduce_kernel,
                dim=self.num_envs,
                inputs=[self.pair_bits, self._pairs_wp, self._has_wp, self.num_words],
                device=self.wp_device,
            )


# ============================================================================
# Standalone CUDA-Graph-Accelerated MuJoCo-Warp G1 Evaluation Environment
# ============================================================================


@contextmanager
def _suspend_gc() -> Iterator[None]:
    enabled = gc.isenabled()
    gc.disable()
    try:
        yield
    finally:
        if enabled:
            gc.enable()


def _make_self_collision_scene_xml(orig_scene_xml: Path, temp_files: list[Path]) -> Path:
    """Create a temporary scene XML identical to scene_g1_eval.xml with robot conaffinity=1."""
    robot_dir = orig_scene_xml.parent
    orig_robot_xml = (robot_dir / "g1_eval.xml").read_text(encoding="utf-8")
    abs_meshdir = str((robot_dir / "meshes").resolve())
    robot_sc = orig_robot_xml.replace('meshdir="meshes"', f'meshdir="{abs_meshdir}"').replace(
        'contype="1" conaffinity="0"', 'contype="1" conaffinity="1"'
    )
    fd_r, tmp_r = tempfile.mkstemp(prefix="g1_eval_sc_", suffix=".xml")
    os.close(fd_r)
    tmp_robot_path = Path(tmp_r)
    tmp_robot_path.write_text(robot_sc, encoding="utf-8")
    temp_files.append(tmp_robot_path)

    orig_scene = orig_scene_xml.read_text(encoding="utf-8")
    scene_sc = orig_scene.replace('file="g1_eval.xml"', f'file="{tmp_robot_path}"')
    fd_s, tmp_s = tempfile.mkstemp(prefix="scene_g1_eval_sc_", suffix=".xml")
    os.close(fd_s)
    tmp_scene_path = Path(tmp_s)
    tmp_scene_path.write_text(scene_sc, encoding="utf-8")
    temp_files.append(tmp_scene_path)
    return tmp_scene_path


class MJWarpG1EvalEnv:
    """Direct, dependency-free MuJoCo-Warp G1 deterministic evaluator environment."""

    def __init__(
        self,
        motion_files: Sequence[str],
        num_envs: int,
        *,
        scene_xml: Path,
        robot_xml: Path = DEFAULT_EVAL_ROBOT_XML,
        device_str: str = "cuda:0",
        sim_dt: float = 0.005,
        substeps: int = 4,
        nconmax: int = 128,
        njmax: int = 500,
        compile_mdp: bool = True,
        src_fps: float = 30.0,
    ) -> None:
        import mujoco
        import mujoco_warp as mjw
        import warp as wp

        wp.init()
        self._mujoco = mujoco
        self._mjw = mjw
        self._wp = wp

        self.device = torch.device(device_str)
        torch.cuda.set_device(self.device)
        self.wp_device = wp.device_from_torch(self.device)
        wp.set_device(self.wp_device)
        self.num_envs = int(num_envs)
        self.sim_dt = float(sim_dt)
        self.substeps = int(substeps)
        self.compile_mdp = bool(compile_mdp)
        self.scene_xml = Path(scene_xml).resolve()

        # Compile CPU MuJoCo model with exact deterministic eval friction=1.0 on floor & robot geoms
        self.cpu_model = mujoco.MjModel.from_xml_path(str(self.scene_xml))
        self.cpu_model.opt.timestep = self.sim_dt
        floor_id = mujoco.mj_name2id(self.cpu_model, mujoco.mjtObj.mjOBJ_GEOM, "floor")
        if floor_id >= 0:
            self.cpu_model.geom_friction[floor_id, 0] = 1.0
        for gname in COLLISION_GEOM_NAMES:
            gid = mujoco.mj_name2id(self.cpu_model, mujoco.mjtObj.mjOBJ_GEOM, gname)
            if gid >= 0:
                self.cpu_model.geom_friction[gid, 0] = 1.0

        with wp.ScopedDevice(self.wp_device):
            self.mw = mjw.put_model(self.cpu_model)
            self.dw = mjw.make_data(
                self.cpu_model,
                nworld=self.num_envs,
                nconmax=int(nconmax),
                njmax=int(njmax),
            )
            self._reset_mask_wp = wp.zeros((self.num_envs,), dtype=wp.bool, device=self.wp_device)
            self._reset_mask_t = wp.to_torch(self._reset_mask_wp)

        # Direct zero-copy PyTorch views over MuJoCo-Warp device tensors
        self.qpos_t = wp.to_torch(self.dw.qpos)  # [N, 36]: p(3), qwxyz(4), q(29)
        self.qvel_t = wp.to_torch(self.dw.qvel)  # [N, 35]: v_w(3), w_body(3), qd(29)
        self.ctrl_t = wp.to_torch(self.dw.ctrl)  # [N, 29]

        # Kinematics, motion library, and MDP
        self.kin = G1KinematicsTorch(robot_xml, self.device)
        self.motion = StandaloneMotionLib(motion_files, self.kin, self.device, src_fps=src_fps)
        self.default_q = torch.tensor(Q0_NP_F32, dtype=torch.float32, device=self.device)
        self.alpha = torch.tensor([action_scale(n) for n in G1_JOINT_NAMES], dtype=torch.float32, device=self.device)
        self.mdp = BeyondMimicMDP(self.kin, self.motion, self.default_q)

        # Episode bookkeeping
        self.f = torch.zeros((self.num_envs,), dtype=torch.long, device=self.device)
        self.a_prev = torch.zeros((self.num_envs, NUM_JOINTS), dtype=torch.float32, device=self.device)

        # Warm up and optionally capture Warp CUDA graphs for step / kinematics / reset_data
        self._step_graph = None
        self._kinematics_graph = None
        self._reset_graph = None
        self._init_warp_graphs()

    def _init_warp_graphs(self) -> None:
        wp = self._wp
        mjw = self._mjw
        stream = wp.stream_from_torch(torch.cuda.current_stream(self.device))
        with wp.ScopedDevice(self.wp_device), wp.ScopedStream(stream):
            mjw.forward(self.mw, self.dw)
        torch.cuda.synchronize(self.device)

        try:
            drv = wp.get_cuda_driver_version()
            if drv is None or tuple(drv) < (12, 4) or not bool(wp.is_mempool_enabled(self.wp_device)):
                return
            with _suspend_gc(), wp.ScopedDevice(self.wp_device):
                with wp.ScopedCapture() as cap_step:
                    mjw.step(self.mw, self.dw)
                with wp.ScopedCapture() as cap_kin:
                    mjw.kinematics(self.mw, self.dw)
                with wp.ScopedCapture() as cap_rst:
                    mjw.reset_data(self.mw, self.dw, reset=self._reset_mask_wp)
            self._step_graph = cap_step.graph
            self._kinematics_graph = cap_kin.graph
            self._reset_graph = cap_rst.graph
        except Exception:
            self._step_graph = None
            self._kinematics_graph = None
            self._reset_graph = None

    def _run_reset_data(self) -> None:
        wp = self._wp
        stream = wp.stream_from_torch(torch.cuda.current_stream(self.device))
        with wp.ScopedDevice(self.wp_device), wp.ScopedStream(stream):
            if self._reset_graph is not None:
                wp.capture_launch(self._reset_graph)
            else:
                self._mjw.reset_data(self.mw, self.dw, reset=self._reset_mask_wp)

    def _run_kinematics(self) -> None:
        wp = self._wp
        stream = wp.stream_from_torch(torch.cuda.current_stream(self.device))
        with wp.ScopedDevice(self.wp_device), wp.ScopedStream(stream):
            if self._kinematics_graph is not None:
                wp.capture_launch(self._kinematics_graph)
            else:
                self._mjw.kinematics(self.mw, self.dw)

    def _run_substeps(self) -> None:
        wp = self._wp
        stream = wp.stream_from_torch(torch.cuda.current_stream(self.device))
        with wp.ScopedDevice(self.wp_device), wp.ScopedStream(stream):
            if self._step_graph is not None:
                for _ in range(self.substeps):
                    wp.capture_launch(self._step_graph)
            else:
                for _ in range(self.substeps):
                    self._mjw.step(self.mw, self.dw)

    def read_state(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (p, R, v_world, w_world, q, qd) directly from MuJoCo-Warp live GPU tensors."""
        p = self.qpos_t[:, 0:3].clone()
        R = quat_to_mat(self.qpos_t[:, 3:7])
        q = self.qpos_t[:, 7:36].clone()
        v_world = self.qvel_t[:, 0:3].clone()
        w_world = matvec(R, self.qvel_t[:, 3:6])
        qd = self.qvel_t[:, 6:35].clone()
        return p, R, v_world, w_world, q, qd

    def reset_to_frames(
        self, frames: torch.Tensor, env_ids: torch.Tensor | None = None
    ) -> tuple[tuple[torch.Tensor, ...], torch.Tensor]:
        """Deterministically reset all or selected environments to exact motion frames."""
        frames = frames.to(device=self.device, dtype=torch.long)
        if env_ids is None:
            self._reset_mask_t.fill_(True)
            self._run_reset_data()
            p, R, v, w, q, qd = self.motion.ref_state(frames)
            q_clamped = torch.clamp(q, self.kin.q_lo, self.kin.q_hi)
            self.qpos_t[:, 0:3] = p
            self.qpos_t[:, 3:7] = mat_to_quat(R)
            self.qpos_t[:, 7:36] = q_clamped
            self.qvel_t[:, 0:3] = v
            self.qvel_t[:, 3:6] = matvec(R.transpose(-1, -2), w)
            self.qvel_t[:, 6:35] = qd
            self.f.copy_(frames)
            self.a_prev.zero_()
        else:
            ids = env_ids.to(device=self.device, dtype=torch.long)
            self._reset_mask_t.zero_()
            self._reset_mask_t[ids] = True
            self._run_reset_data()
            p, R, v, w, q, qd = self.motion.ref_state(frames)
            q_clamped = torch.clamp(q, self.kin.q_lo, self.kin.q_hi)
            self.qpos_t[ids, 0:3] = p
            self.qpos_t[ids, 3:7] = mat_to_quat(R)
            self.qpos_t[ids, 7:36] = q_clamped
            self.qvel_t[ids, 0:3] = v
            self.qvel_t[ids, 3:6] = matvec(R.transpose(-1, -2), w)
            self.qvel_t[ids, 6:35] = qd
            self.f[ids] = frames
            self.a_prev[ids] = 0.0
        self._run_kinematics()
        return self.read_state(), self.f.clone()

    def step(
        self,
        env_action: torch.Tensor,
        *,
        sc_detector: MJWarpSelfContactDetector | None = None,
    ) -> dict[str, Any]:
        """Advance physics by 4 x 5 ms substeps (no auto-reset; caller recycles slots)."""
        a_prev_snapshot = self.a_prev.clone()
        f_prev = self.f.clone()
        self.ctrl_t.copy_(self.default_q.unsqueeze(0) + self.alpha.unsqueeze(0) * env_action)
        self._run_substeps()
        if sc_detector is not None:
            if not sc_detector.live_physics:
                self._run_kinematics()
            sc_detector.detect()

        state1 = self.read_state()
        clip_end = self.motion.clip_end[self.motion.clip_id[f_prev]]
        f1_raw = f_prev + 1
        f1 = torch.minimum(f1_raw, clip_end)
        nonfinite = (
            (~torch.isfinite(self.qpos_t).all(dim=-1))
            | (~torch.isfinite(self.qvel_t).all(dim=-1))
        )
        term = self.mdp.termination(state1, f1) | nonfinite
        done = term | (f1_raw >= clip_end)

        self.f.copy_(f1)
        self.a_prev.copy_(env_action)
        return {
            "state1": state1,
            "f_prev": f_prev,
            "f1": f1,
            "a": env_action,
            "a_prev": a_prev_snapshot,
            "term": term,
            "done": done,
            "nonfinite": nonfinite,
        }

    def close(self) -> None:
        self._step_graph = None
        self._kinematics_graph = None
        self._reset_graph = None


# ============================================================================
# Standalone MimicDuo Deployable Policy Adapter (Zero Privileged Leakage)
# ============================================================================


class MimicDuoMJWarpAdapter:
    """Self-contained deployable `FlashSACActor` adapter for `MJWarpG1EvalEnv`."""

    def __init__(
        self,
        env: MJWarpG1EvalEnv,
        ckpt_path: Path,
        method: str,
        policy_mode: str,
        device: torch.device,
        *,
        residual_action_override: bool | None = None,
        allow_non_deployable: bool = False,
    ) -> None:
        self.env = env
        self.kin = env.kin
        self.motion = env.motion
        self.num_envs = int(env.num_envs)
        self.device = device
        self.method = str(method)
        self.policy_mode = str(policy_mode)

        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        cargs = ck.get("args", ck.get("config", {})) or {}
        if isinstance(ck.get("learner"), Mapping):
            learner = ck["learner"]
            cfg = learner.get("cfg", ck.get("cfg", cargs)) or {}
            sd_online = learner.get("actor")
            sd_ema = learner.get("eval_actor") or learner.get("actor_ema")
            nsd = learner.get("actor_obs_norm")
            key_prefix = "learner."
        else:
            cfg = ck.get("cfg", cargs) or {}
            sd_online = ck.get("actor")
            sd_ema = ck.get("eval_actor") or ck.get("actor_ema")
            nsd = ck.get("actor_obs_norm")
            key_prefix = ""

        if policy_mode == "online":
            assert sd_online is not None, f"Online actor state_dict missing in {ckpt_path}"
            sd = sd_online
            self.actor_key = f"{key_prefix}actor"
            self.resolved_policy_mode = "online"
        else:
            if sd_ema is not None:
                sd = sd_ema
                self.actor_key = f"{key_prefix}eval_actor"
                self.resolved_policy_mode = "ema"
            else:
                assert sd_online is not None, f"No actor weights found in {ckpt_path}"
                sd = sd_online
                self.actor_key = f"{key_prefix}actor"
                self.resolved_policy_mode = "online_fallback"

        actor_obs_mode = str(cargs.get("actor_obs_mode", "deployable"))
        self.obs_hist_len = int(cargs.get("obs_hist", 10))
        raw_goal_offsets = cargs.get("goal_offsets", cfg.get("goal_offsets", None))
        parsed_goal_offsets: tuple[int, ...] | None = None
        if raw_goal_offsets is not None:
            if isinstance(raw_goal_offsets, str):
                toks = [t.strip() for t in raw_goal_offsets.split(",") if t.strip()]
                if toks:
                    parsed_goal_offsets = tuple(int(t) for t in toks)
            else:
                seq = tuple(int(x) for x in raw_goal_offsets)
                if seq:
                    parsed_goal_offsets = seq
            if parsed_goal_offsets is not None and any(x < 0 for x in parsed_goal_offsets):
                raise ValueError(f"Invalid negative goal_offsets in {ckpt_path}: {parsed_goal_offsets}")
        self.goal_steps = (
            len(parsed_goal_offsets)
            if parsed_goal_offsets is not None
            else int(cargs.get("goal_steps", 8))
        )
        goal_offsets = parsed_goal_offsets if parsed_goal_offsets is not None else tuple(range(self.goal_steps))
        self._goal_offsets = torch.tensor(goal_offsets, dtype=torch.long, device=device)

        self.ori_mode = str(cargs.get("ori_mode", "full6d"))
        self.anchor_body = str(cargs.get("root_anchor_mode", cfg.get("root_anchor_mode", "torso")))
        self.obs_ori_hist = bool(cargs.get("obs_ori_hist", cfg.get("obs_ori_hist", False)))
        self.goal_rel_pos_full6d = bool(cargs.get("goal_rel_pos_full6d", cfg.get("goal_rel_pos_full6d", False)))
        self.action_range = float(cargs.get("action_range", 2.0))
        self.obs_applied_action = bool(cargs.get("obs_applied_action", cfg.get("obs_applied_action", False)))
        self.uses_residual_action = (
            bool(cargs.get("residual_action", True))
            if residual_action_override is None
            else bool(residual_action_override)
        )

        cfg_eff = dict(cfg)
        if isinstance(ck.get("actor_arch"), Mapping):
            cfg_eff.update(ck["actor_arch"])
        if isinstance(cfg.get("actor_arch"), Mapping):
            cfg_eff.update(cfg["actor_arch"])
        cfg_eff.setdefault("algo", "symsapo" if method == "mimicduo" else method)

        actor = FlashSACActor.from_checkpoint(sd, cfg=cfg_eff, cargs=cargs, device=device)
        actor.eval()
        input_dim = int(actor.input_dim)
        action_dim = int(actor.action_dim)
        emb_norm = str(actor.emb_norm_type)

        # Strictly verify ZERO privileged observation leakage
        goal_frame_dim = 73 if self.goal_rel_pos_full6d else 68
        self.hist_frame_dim = 99 if self.obs_ori_hist else 93
        hist_total_dim = self.obs_hist_len * self.hist_frame_dim + (0 if self.obs_ori_hist else 6)
        base_deployable_dim = hist_total_dim + self.goal_steps * goal_frame_dim
        self.use_pi_body = bool(cargs.get("actor_pi_body", cfg.get("use_pi_body", False))) or (
            input_dim == base_deployable_dim + 224
        )
        expected_deployable_dim = base_deployable_dim + (224 if self.use_pi_body else 0)
        if actor_obs_mode != "deployable" or input_dim != expected_deployable_dim:
            if not allow_non_deployable:
                raise ValueError(
                    f"Privileged observation leakage guard tripped for {ckpt_path}: "
                    f"actor_obs_mode={actor_obs_mode!r}, input_dim={input_dim}, "
                    f"expected deployable dim={expected_deployable_dim}."
                )
        assert input_dim == expected_deployable_dim
        self.deployable_verified = True

        self.pi_body_fn = G1LocalPiBodyTorch(device=device) if self.use_pi_body else None
        self.action_prior_rho = float(cargs.get("action_prior_rho", cfg.get("action_prior_rho", 0.0)))
        self.default_q = env.default_q
        self.alpha = env.alpha
        self.inv_alpha = 1.0 / self.alpha
        kp_t = torch.tensor([_kp(motor_of(n)[2]) for n in G1_JOINT_NAMES], dtype=torch.float32, device=device)
        effort_t = torch.tensor([motor_of(n)[0] for n in G1_JOINT_NAMES], dtype=torch.float32, device=device)
        ext = effort_t / kp_t
        self.ctrl_lo = env.kin.q_lo - ext
        self.ctrl_hi = env.kin.q_hi + ext
        kd_over_kp = torch.tensor(
            [_kd(motor_of(n)[2]) / _kp(motor_of(n)[2]) for n in G1_JOINT_NAMES],
            dtype=torch.float32,
            device=device,
        )
        self._prior_vel_coeff = (self.action_prior_rho * kd_over_kp) / self.alpha

        # Precompute pelvis -> torso_link 3-joint ancestor chain for O(1) torso FK
        chain: list[int] = []
        idx_b = int(self.kin.tracked_idx[NM_TORSO_TRACKED_IDX])
        while idx_b > 0:
            chain.append(idx_b)
            idx_b = int(self.kin.parent[idx_b])
        chain.reverse()
        self._torso_chain = tuple(chain)

        self.actor = actor
        self.obs_norm: FastRunningNorm | None = None
        if nsd is not None:
            self.obs_norm = FastRunningNorm(
                int(nsd["dim"]),
                device=device,
                eps=float(nsd["eps"]),
                clip=float(nsd["clip"]),
            )
            self.obs_norm.load_state_dict(nsd)

        sym_tag = "_sym" if emb_norm == "rms" else ""
        ge_tag = f"_ge{actor.goal_enc_dim}" if actor.goal_enc_dim > 0 else ""
        pb_tag = "_pibody" if self.use_pi_body else ""
        if actor.is_pyramid and actor.hidden_dims is not None:
            trunk_tag = "pyr" + "x".join(str(d) for d in actor.hidden_dims)
        else:
            trunk_tag = f"h{actor.hidden_dim}b{len(actor.encoder)}"
        self.policy_type = f"{method}/flashsac{sym_tag}{ge_tag}{pb_tag}_{trunk_tag}_{self.ori_mode}"

        self.proprio_hist = torch.zeros(
            (self.num_envs, self.obs_hist_len, self.hist_frame_dim), dtype=torch.float32, device=device
        )
        self.prev_a_nm = torch.zeros((self.num_envs, NUM_JOINTS), dtype=torch.float32, device=device)
        self.fresh = torch.ones((self.num_envs,), dtype=torch.bool, device=device)
        self._action_tanh_buf = torch.empty((self.num_envs, action_dim), dtype=torch.float32, device=device)

    def restart(self) -> None:
        self.prev_a_nm.zero_()
        self.fresh.fill_(True)

    def restart_rows(self, env_ids: torch.Tensor) -> None:
        self.prev_a_nm[env_ids] = 0.0
        self.fresh[env_ids] = True

    def _compute_torso_R(self, R_pelvis: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
        R_cur = R_pelvis
        for b_idx in self._torso_chain:
            j_idx = self.kin.joint_idx[b_idx]
            R_off = matmul(R_cur, self.kin.off_R[b_idx])
            R_cur = matmul(R_off, axis_angle_to_mat(self.kin.axes[b_idx], q[..., j_idx]))
        return R_cur

    def _compute_anchor_ori6d(self, R: torch.Tensor, q: torch.Tensor, f: torch.Tensor) -> torch.Tensor:
        if self.ori_mode == "tilt_only":
            return _compute_tilt_ori6d_colmajor(R, self.motion.ref_state(f)[1])
        if self.anchor_body == "pelvis":
            ref_R = self.motion.ref_state(f)[1]
            return _mat_to_6d_colmajor(matmul(R.transpose(-1, -2), ref_R))
        body_R = self._compute_torso_R(R, q)
        if self.motion.compact:
            rs = self.motion.ref_state(f)
            ref_body_R = self._compute_torso_R(rs[1], rs[4])
        else:
            ref_body_R = self.motion.body_state(f)[1][:, NM_TORSO_TRACKED_IDX]
        return _mat_to_6d_colmajor(matmul(body_R.transpose(-1, -2), ref_body_R))

    def _compute_goal_ref_68d(self, f: torch.Tensor) -> torch.Tensor:
        clip_end = self.motion.clip_end[self.motion.clip_id[f]]
        idx = torch.minimum(f.unsqueeze(-1) + self._goal_offsets.unsqueeze(0), clip_end.unsqueeze(-1))
        B, K = idx.shape
        ref_p, ref_R, ref_v, ref_w, ref_q, ref_qd = self.motion.ref_state(idx.reshape(-1))
        grav = -ref_R[..., 2, :]
        w_body = matvec(ref_R.transpose(-1, -2), ref_w)
        lin_h = matvec(_yaw_mat_exact(ref_R).transpose(-1, -2), ref_v)
        feat = torch.cat(
            (ref_q - self.default_q, ref_qd * NM_SCALE_JVEL, grav, w_body * NM_SCALE_AVEL, lin_h, ref_p[..., 2:3]),
            dim=-1,
        )
        return feat.reshape(B, K * 68)

    def _compute_goal_ref_73d(self, f: torch.Tensor) -> torch.Tensor:
        clip_end = self.motion.clip_end[self.motion.clip_id[f]]
        idx = torch.minimum(f.unsqueeze(-1) + self._goal_offsets.unsqueeze(0), clip_end.unsqueeze(-1))
        B, K = idx.shape
        cur_p, cur_R = self.motion.ref_state(f)[:2]
        heading_t = _yaw_mat_exact(cur_R).transpose(-1, -2).unsqueeze(1)
        ref_p, ref_R, ref_v, ref_w, ref_q, ref_qd = self.motion.ref_state(idx.reshape(-1))
        ref_p = ref_p.reshape(B, K, 3)
        ref_R = ref_R.reshape(B, K, 3, 3)
        ref_v = ref_v.reshape(B, K, 3)
        ref_w = ref_w.reshape(B, K, 3)
        ref_q = ref_q.reshape(B, K, NUM_JOINTS)
        ref_qd = ref_qd.reshape(B, K, NUM_JOINTS)
        dp3 = matvec(heading_t, ref_p - cur_p.unsqueeze(1))
        rot6d = _mat_to_6d_colmajor(matmul(heading_t, ref_R))
        Rt = ref_R.transpose(-1, -2)
        v_local = matvec(Rt, ref_v)
        w_local = matvec(Rt, ref_w) * NM_SCALE_AVEL
        feat = torch.cat(
            (dp3, rot6d, v_local, w_local, ref_q - self.default_q, ref_qd * NM_SCALE_JVEL),
            dim=-1,
        )
        return feat.reshape(B, K * 73)

    @torch.inference_mode()
    def act(self, state: tuple[torch.Tensor, ...], f: torch.Tensor) -> torch.Tensor:
        _, R, _, w_world, q, qd = state
        Rt = R.transpose(-1, -2)
        w_body = matvec(Rt, w_world)
        grav_b = -R[..., 2, :]
        ori6 = self._compute_anchor_ori6d(R, q, f)

        prop = torch.cat(
            (q - self.default_q, qd * NM_SCALE_JVEL, w_body * NM_SCALE_AVEL, grav_b, self.prev_a_nm),
            dim=-1,
        )
        frame_feat = torch.cat((prop, ori6), dim=-1) if self.obs_ori_hist else prop
        shifted = torch.cat((self.proprio_hist[:, 1:], frame_feat.unsqueeze(1)), dim=1)
        self.proprio_hist.copy_(
            torch.where(self.fresh[:, None, None], frame_feat.unsqueeze(1).expand_as(self.proprio_hist), shifted)
        )
        self.fresh.zero_()
        hist_flat = self.proprio_hist.reshape(self.num_envs, self.obs_hist_len * self.hist_frame_dim)

        g_ref = self._compute_goal_ref_73d(f) if self.goal_rel_pos_full6d else self._compute_goal_ref_68d(f)
        clip_end = self.motion.clip_end[self.motion.clip_id[f]]
        f_next = torch.minimum(f + 1, clip_end)

        if self.use_pi_body:
            assert self.pi_body_fn is not None
            up_rob = R[..., 2, :]
            _, ref_R1, _, ref_w1, ref_q1, ref_qd1 = self.motion.ref_state(f_next)
            w_ref_loc = matvec(ref_R1.transpose(-1, -2), ref_w1)
            up_ref = ref_R1[..., 2, :]
            pi_b = self.pi_body_fn.compute(q, qd, w_body, up_rob, ref_q1, ref_qd1, w_ref_loc, up_ref)
            raw = (
                torch.cat((hist_flat, pi_b, g_ref), dim=-1)
                if self.obs_ori_hist
                else torch.cat((hist_flat, ori6, pi_b, g_ref), dim=-1)
            )
        else:
            raw = (
                torch.cat((hist_flat, g_ref), dim=-1)
                if self.obs_ori_hist
                else torch.cat((hist_flat, ori6, g_ref), dim=-1)
            )

        aobs = self.obs_norm.apply_fwd_copy(raw) if self.obs_norm is not None else raw

        prev_tf32 = torch.backends.cuda.matmul.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = False
        try:
            self.actor.explore_in_place(aobs, self._action_tanh_buf, deterministic=True, use_amp=False)
        finally:
            torch.backends.cuda.matmul.allow_tf32 = prev_tf32

        a_nm = self._action_tanh_buf * self.action_range
        if self.action_prior_rho != 0.0:
            ref_qd1 = self.motion.ref_state(f_next)[5]
            a_nm = a_nm + ref_qd1 * self._prior_vel_coeff.unsqueeze(0)

        base = self.motion.ref_state(f_next)[4] if self.uses_residual_action else self.default_q.unsqueeze(0)
        q_target = torch.clamp(base + self.alpha * a_nm, self.ctrl_lo, self.ctrl_hi)
        if self.obs_applied_action:
            self.prev_a_nm.copy_((q_target - base) * self.inv_alpha)
        else:
            self.prev_a_nm.copy_(a_nm)
        return (q_target - self.default_q) * self.inv_alpha


# ============================================================================
# Dataset Resolution & Deterministic Length-Stratified Subsetting
# ============================================================================


def _resolve_library_file(filename: str) -> Path:
    candidates: list[Path] = []
    if filename in ("bones_seed_compact.pt", "bones_seed_129514_compact.pt") and os.environ.get("BONES_PT"):
        candidates.append(Path(os.environ["BONES_PT"]).expanduser())
    if os.environ.get("MOTION_DATA_DIR"):
        candidates.append(Path(os.environ["MOTION_DATA_DIR"]).expanduser() / filename)
    candidates.extend([
        REPO_ROOT / "data" / "library" / filename,
        REPO_ROOT / "data" / filename,
    ])
    for p in candidates:
        if p.is_file():
            return p
    raise FileNotFoundError(
        f"Could not find motion library {filename!r}. Pass --motion-pt /path/to/file.pt or set BONES_PT."
    )


def _stratified_subset_indices(lengths: Sequence[int], subset: int) -> list[int]:
    n = len(lengths)
    if subset <= 0 or subset >= n:
        return list(range(n))
    order = np.argsort(np.asarray(lengths, dtype=np.int64), kind="stable")
    pos = np.floor((np.arange(subset, dtype=np.float64) + 0.5) * n / subset).astype(np.int64)
    pos = np.clip(pos, 0, n - 1)
    selected = order[pos].tolist()
    assert len(set(selected)) == subset
    return selected


def resolve_motion_files(
    dataset: str,
    motion_pt: str | None,
    subset: int,
    temp_files: list[Path],
) -> tuple[list[str], int]:
    """Resolve compact `.pt` or CSV directory and optionally materialize a stratified subset."""
    if motion_pt is not None:
        mp = Path(motion_pt).expanduser().resolve()
        if mp.is_dir():
            files = sorted(glob.glob(str(mp / "*.csv")))
            if not files:
                raise FileNotFoundError(f"No CSV files in {mp}")
            if 0 < subset < len(files):
                lens = [sum(1 for ln in open(f) if ln.strip() and not ln.lstrip().startswith("#")) for f in files]
                idx = _stratified_subset_indices(lens, subset)
                files = [files[i] for i in idx]
            return files, len(files)
        if not mp.is_file():
            raise FileNotFoundError(f"--motion-pt not found: {mp}")
        compact_path = mp
    elif dataset == "lafan1":
        if not os.environ.get("LAFAN1_DIR"):
            raise FileNotFoundError("For --dataset lafan1, pass --motion-pt /path/to/lafan1_csv_dir or set LAFAN1_DIR.")
        lafan_dir = Path(os.environ["LAFAN1_DIR"]).expanduser().resolve()
        files = sorted(glob.glob(str(lafan_dir / "*.csv")))
        if not files:
            raise FileNotFoundError(f"No LAFAN1 CSVs found in {lafan_dir}")
        if 0 < subset < len(files):
            lens = [sum(1 for ln in open(f) if ln.strip() and not ln.lstrip().startswith("#")) for f in files]
            idx = _stratified_subset_indices(lens, subset)
            files = [files[i] for i in idx]
        return files, len(files)
    elif dataset == "bones_seed":
        try:
            compact_path = _resolve_library_file("bones_seed_129514_compact.pt")
        except FileNotFoundError:
            compact_path = _resolve_library_file("bones_seed_compact.pt")
    else:
        raise ValueError(f"Unknown dataset: {dataset!r}")

    pack = torch.load(compact_path, map_location="cpu", weights_only=True, mmap=True)
    total_clips = len(pack["lengths"])
    if subset <= 0 or subset >= total_clips:
        return [str(compact_path)], total_clips

    sel_idx = _stratified_subset_indices(pack["lengths"], subset)
    ref = pack["ref"]
    names = pack["names"]
    starts = pack["starts"]
    lengths = pack["lengths"]

    sub_names: list[str] = []
    sub_starts: list[int] = []
    sub_lengths: list[int] = []
    chunks: list[torch.Tensor] = []
    cursor = 0
    for i in sel_idx:
        s = int(starts[i])
        l = int(lengths[i])
        sub_names.append(names[i])
        sub_starts.append(cursor)
        sub_lengths.append(l)
        chunks.append(ref[s : s + l].clone())
        cursor += l
    sub_pack = {"ref": torch.cat(chunks, dim=0), "names": sub_names, "starts": sub_starts, "lengths": sub_lengths}
    fd, tmp_name = tempfile.mkstemp(prefix=f"eval_subset_{dataset}_{subset}_", suffix=".pt")
    os.close(fd)
    tmp_path = Path(tmp_name)
    torch.save(sub_pack, tmp_path)
    temp_files.append(tmp_path)
    return [str(tmp_path)], len(sub_names)


def build_eval_env(
    motion_files: Sequence[str],
    num_envs: int,
    *,
    method: str = "mimicduo",
    ckpt_path: Path | None = None,
    device_str: str = "cuda:0",
    compile_mdp: bool = True,
    self_collision_physics: bool = False,
    temp_files: list[Path] | None = None,
) -> tuple[MJWarpG1EvalEnv, Path]:
    del method, ckpt_path
    if temp_files is None:
        temp_files = []
    scene_xml = DEFAULT_EVAL_SCENE_XML.resolve()
    if self_collision_physics:
        scene_xml = _make_self_collision_scene_xml(scene_xml, temp_files)
    env = MJWarpG1EvalEnv(
        motion_files,
        num_envs,
        scene_xml=scene_xml,
        robot_xml=DEFAULT_EVAL_ROBOT_XML.resolve(),
        device_str=device_str,
        compile_mdp=compile_mdp,
    )
    return env, scene_xml


def build_adapter(
    env: MJWarpG1EvalEnv,
    method: str,
    ckpt_path: Path,
    policy_mode: str,
    device: torch.device,
    *,
    residual_action_override: bool | None = None,
    allow_non_deployable: bool = False,
) -> MimicDuoMJWarpAdapter:
    if method not in METHODS:
        raise ValueError(f"Unknown method: {method!r}; supported: {METHODS}")
    return MimicDuoMJWarpAdapter(
        env,
        ckpt_path,
        method,
        policy_mode,
        device,
        residual_action_override=residual_action_override,
        allow_non_deployable=allow_non_deployable,
    )


# ============================================================================
# Main GPU-Vectorized Single-Pass Strict Evaluation Loop
# ============================================================================


@torch.inference_mode()
def run_unified_evaluation(
    env: MJWarpG1EvalEnv,
    adapter: MimicDuoMJWarpAdapter,
    scene_xml: Path,
    *,
    refill_every: int = 1,
    self_collision_physics: bool = False,
    enable_self_contact_probe: bool = True,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run all clips once from frame 0, computing all strict metrics on GPU."""
    device = env.device
    mdp = env.mdp
    motion = env.motion
    kin = env.kin
    num_clips = len(motion.names)
    num_envs = int(env.num_envs)
    assert 1 <= num_envs <= num_clips, f"num_envs={num_envs} must be in [1, {num_clips}]"

    sc_detector: MJWarpSelfContactDetector | None = None
    if enable_self_contact_probe:
        sc_detector = MJWarpSelfContactDetector(
            env.dw,
            scene_xml,
            num_envs,
            device,
            live_physics=self_collision_physics,
        )

    use_compiled = bool(env.compile_mdp)

    def _compute_step_reward_and_metrics(
        p1: torch.Tensor,
        R1: torch.Tensor,
        v1: torch.Tensor,
        w1: torch.Tensor,
        q1: torch.Tensor,
        qd1: torch.Tensor,
        ref_p: torch.Tensor,
        ref_R: torch.Tensor,
        ref_q: torch.Tensor,
        ref_body_p: torch.Tensor,
        ref_body_R: torch.Tensor,
        ref_body_v: torch.Tensor,
        ref_body_w: torch.Tensor,
        prev_bv: torch.Tensor,
        prev_rbv: torch.Tensor,
        a_cur: torch.Tensor,
        a_prev: torch.Tensor,
        default_q_t: torch.Tensor,
        alpha_t: torch.Tensor,
        kp_t: torch.Tensor,
        kd_t: torch.Tensor,
        effort_thr_t: torch.Tensor,
        soft_lo_t: torch.Tensor,
        soft_hi_t: torch.Tensor,
    ):
        body_p, body_R, body_v, body_w = kin.forward(p1, R1, v1, w1, q1, qd1)
        delta_R = _yaw_mat_exact(matmul(R1, ref_R.transpose(-1, -2)))
        anchor = torch.cat((p1[..., :2], ref_p[..., 2:3]), dim=-1)
        ref_body_p_re = anchor.unsqueeze(-2) + matvec(delta_R.unsqueeze(-3), ref_body_p - ref_p.unsqueeze(-2))
        ref_body_R_re = matmul(delta_R.unsqueeze(-3), ref_body_R)

        cfg = mdp.cfg
        e_pos = ((ref_body_p_re - body_p) ** 2).sum(-1).mean(-1)
        e_ori = rot_angle_sq(ref_body_R_re, body_R).mean(-1)
        e_lv = ((ref_body_v - body_v) ** 2).sum(-1).mean(-1)
        e_av = ((ref_body_w - body_w) ** 2).sum(-1).mean(-1)
        e_rp = ((ref_p - p1) ** 2).sum(-1)
        e_ro = rot_angle_sq(ref_R, R1)
        tracking = (
            torch.exp(-e_pos / (cfg.body_pos_std**2))
            + torch.exp(-e_ori / (cfg.body_ori_std**2))
            + torch.exp(-e_lv / (cfg.body_linvel_std**2))
            + torch.exp(-e_av / (cfg.body_angvel_std**2))
            + 0.5 * torch.exp(-e_rp / (cfg.root_pos_std**2))
            + 0.5 * torch.exp(-e_ro / (cfg.root_ori_std**2))
        )
        act_rate = ((a_cur - a_prev) ** 2).sum(dim=-1)
        jlim = (torch.relu(q1 - soft_hi_t) + torch.relu(soft_lo_t - q1)).sum(dim=-1)
        rew = (tracking + cfg.w_action_rate * act_rate + cfg.w_joint_limit * jlim) * CONTROL_DT

        g_mpjpe_m = torch.linalg.norm(body_p - ref_body_p, dim=-1).mean(dim=-1)
        l_mpjpe_m = torch.linalg.norm(body_p - ref_body_p_re, dim=-1).mean(dim=-1)
        dq = q1 - ref_q
        jerr_l1 = dq.abs().mean(dim=-1)
        jerr_l2 = torch.linalg.norm(dq, dim=-1) * (1.0 / math.sqrt(NUM_JOINTS))
        ori_body_rad = _rot_angle(ref_body_R_re, body_R).mean(dim=-1)
        ori_root_rad = _rot_angle(ref_R, R1)
        vel_err = torch.linalg.norm(body_v - ref_body_v, dim=-1).mean(dim=-1)
        acc_err = torch.linalg.norm((body_v - prev_bv) - (ref_body_v - prev_rbv), dim=-1).mean(dim=-1) * (
            1.0 / CONTROL_DT
        )
        jlim_viol = ((q1 < soft_lo_t) | (q1 > soft_hi_t)).any(dim=-1).to(torch.float64)
        q_tgt = default_q_t + alpha_t * a_cur
        tau = kp_t * (q_tgt - q1) - kd_t * qd1
        torque_sat_frac = (tau.abs() >= effort_thr_t).to(torch.float64).mean(dim=-1)
        return (
            rew,
            body_v,
            g_mpjpe_m,
            l_mpjpe_m,
            jerr_l1,
            jerr_l2,
            ori_body_rad,
            ori_root_rad,
            vel_err,
            acc_err,
            act_rate,
            jlim_viol,
            torque_sat_frac,
        )

    step_metrics_fn = torch.compile(_compute_step_reward_and_metrics) if use_compiled else _compute_step_reward_and_metrics
    compiled_ref_body_state = (
        torch.compile(motion.body_state) if (use_compiled and motion.compact) else motion.body_state
    )

    default_q = env.default_q
    alpha = env.alpha
    kp = torch.tensor([_kp(motor_of(n)[2]) for n in G1_JOINT_NAMES], dtype=torch.float32, device=device)
    kd = torch.tensor([_kd(motor_of(n)[2]) for n in G1_JOINT_NAMES], dtype=torch.float32, device=device)
    effort_thr = 0.99 * torch.tensor([motor_of(n)[0] for n in G1_JOINT_NAMES], dtype=torch.float32, device=device)
    soft_lo = mdp.soft_lo
    soft_hi = mdp.soft_hi

    clip_order = motion.clip_len.argsort(descending=True, stable=True).to(device)
    ordered_starts = motion.clip_start[clip_order].clone()
    assigned = clip_order[:num_envs].clone()
    next_clip = num_envs

    S = num_clips + 1
    sink = torch.full((num_envs,), num_clips, dtype=torch.long, device=device)
    clip_returns = torch.zeros(S, dtype=torch.float64, device=device)
    clip_steps = torch.zeros(S, dtype=torch.int64, device=device)
    clip_failed_cnt = torch.zeros(S, dtype=torch.int64, device=device)
    clip_ori_bad_cnt = torch.zeros(S, dtype=torch.int64, device=device)
    clip_l_mpjpe_sum = torch.zeros(S, dtype=torch.float64, device=device)
    clip_sc_cnt = torch.zeros(S, dtype=torch.int64, device=device)

    tot_steps = torch.zeros((), dtype=torch.float64, device=device)
    tot_g_mpjpe = torch.zeros((), dtype=torch.float64, device=device)
    tot_l_mpjpe = torch.zeros((), dtype=torch.float64, device=device)
    tot_jerr_l1 = torch.zeros((), dtype=torch.float64, device=device)
    tot_jerr_l2 = torch.zeros((), dtype=torch.float64, device=device)
    tot_ori_body = torch.zeros((), dtype=torch.float64, device=device)
    tot_ori_root = torch.zeros((), dtype=torch.float64, device=device)
    tot_vel = torch.zeros((), dtype=torch.float64, device=device)
    tot_acc = torch.zeros((), dtype=torch.float64, device=device)
    tot_acc_steps = torch.zeros((), dtype=torch.float64, device=device)
    tot_act_rate = torch.zeros((), dtype=torch.float64, device=device)
    tot_jlim_viol = torch.zeros((), dtype=torch.float64, device=device)
    tot_torque_sat = torch.zeros((), dtype=torch.float64, device=device)
    tot_sc_steps = torch.zeros((), dtype=torch.float64, device=device)
    tot_sc_pairs = torch.zeros((), dtype=torch.float64, device=device)

    prev_body_v = torch.zeros((num_envs, len(TRACKED_BODIES), 3), dtype=torch.float32, device=device)
    prev_ref_body_v = torch.zeros((num_envs, len(TRACKED_BODIES), 3), dtype=torch.float32, device=device)
    has_prev_vel = torch.zeros((num_envs,), dtype=torch.bool, device=device)
    slot_done = torch.zeros((num_envs,), dtype=torch.bool, device=device)
    zeros_action = torch.zeros((num_envs, NUM_JOINTS), dtype=torch.float32, device=device)

    state_cur, f_cur = env.reset_to_frames(ordered_starts[:num_envs].clone())
    adapter.restart()

    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    t_eval_start = time.perf_counter()

    step_idx = 0
    while True:
        active = (assigned >= 0) & (~slot_done)
        env_action = adapter.act(state_cur, f_cur)
        env_action = torch.where(active.unsqueeze(-1), env_action, zeros_action)

        tr = env.step(env_action, sc_detector=sc_detector)
        state1 = tr["state1"]
        f1 = tr["f1"]
        step_idx += 1

        active_f64 = active.to(torch.float64)
        active_i64 = active.to(torch.int64)
        slot_clip = torch.where(active, assigned, sink)

        ref_p, ref_R, _, _, ref_q, _ = motion.ref_state(f1)
        ref_body_p, ref_body_R, ref_body_v, ref_body_w = compiled_ref_body_state(f1)
        (
            rew,
            body_v,
            g_mpjpe_m,
            l_mpjpe_m,
            jerr_l1,
            jerr_l2,
            ori_body_rad,
            ori_root_rad,
            vel_err,
            acc_err,
            act_rate,
            jlim_viol,
            torque_sat_frac,
        ) = step_metrics_fn(
            state1[0],
            state1[1],
            state1[2],
            state1[3],
            state1[4],
            state1[5],
            ref_p,
            ref_R,
            ref_q,
            ref_body_p,
            ref_body_R,
            ref_body_v,
            ref_body_w,
            prev_body_v,
            prev_ref_body_v,
            tr["a"],
            tr["a_prev"],
            default_q,
            alpha,
            kp,
            kd,
            effort_thr,
            soft_lo,
            soft_hi,
        )
        rew = torch.where(
            tr["nonfinite"],
            torch.zeros_like(rew),
            torch.nan_to_num(rew, nan=0.0, posinf=0.0, neginf=0.0),
        )
        acc_active_f64 = (active & has_prev_vel).to(torch.float64)
        prev_body_v.copy_(body_v)
        prev_ref_body_v.copy_(ref_body_v)
        has_prev_vel.logical_or_(active)

        clip_returns.index_add_(0, slot_clip, rew.to(torch.float64) * active_f64)
        clip_steps.index_add_(0, slot_clip, active_i64)
        clip_failed_cnt.index_add_(0, slot_clip, (tr["term"] & active).to(torch.int64))
        clip_ori_bad_cnt.index_add_(0, slot_clip, ((ori_root_rad > STRICT_ORI_RAD) & active).to(torch.int64))
        clip_l_mpjpe_sum.index_add_(0, slot_clip, torch.nan_to_num(l_mpjpe_m, nan=0.0).to(torch.float64) * active_f64)

        tot_steps.add_(active_f64.sum())
        tot_g_mpjpe.add_((torch.nan_to_num(g_mpjpe_m, nan=0.0).to(torch.float64) * active_f64).sum())
        tot_l_mpjpe.add_((torch.nan_to_num(l_mpjpe_m, nan=0.0).to(torch.float64) * active_f64).sum())
        tot_jerr_l1.add_((torch.nan_to_num(jerr_l1, nan=0.0).to(torch.float64) * active_f64).sum())
        tot_jerr_l2.add_((torch.nan_to_num(jerr_l2, nan=0.0).to(torch.float64) * active_f64).sum())
        tot_ori_body.add_((torch.nan_to_num(ori_body_rad, nan=0.0).to(torch.float64) * active_f64).sum())
        tot_ori_root.add_((torch.nan_to_num(ori_root_rad, nan=0.0).to(torch.float64) * active_f64).sum())
        tot_vel.add_((torch.nan_to_num(vel_err, nan=0.0).to(torch.float64) * active_f64).sum())
        tot_acc.add_((torch.nan_to_num(acc_err, nan=0.0).to(torch.float64) * acc_active_f64).sum())
        tot_acc_steps.add_(acc_active_f64.sum())
        tot_act_rate.add_((act_rate.to(torch.float64) * active_f64).sum())
        tot_jlim_viol.add_((jlim_viol * active_f64).sum())
        tot_torque_sat.add_((torque_sat_frac * active_f64).sum())

        if sc_detector is not None:
            sc_has = sc_detector.has_t
            sc_pairs = sc_detector.pairs_t
            clip_sc_cnt.index_add_(0, slot_clip, (sc_has & active).to(torch.int64))
            tot_sc_steps.add_((sc_has.to(torch.float64) * active_f64).sum())
            tot_sc_pairs.add_((sc_pairs.to(torch.float64) * active_f64).sum())

        slot_done.logical_or_(tr["done"] & active)
        state_cur, f_cur = state1, f1

        if step_idx % refill_every != 0:
            continue

        finished = slot_done.nonzero(as_tuple=False).flatten()
        if finished.numel() > 0:
            reset_count = min(int(finished.numel()), num_clips - next_clip)
            if reset_count > 0:
                reset_ids = finished[:reset_count]
                reset_clips = clip_order[next_clip : next_clip + reset_count]
                state_cur, f_cur = env.reset_to_frames(
                    ordered_starts[next_clip : next_clip + reset_count],
                    env_ids=reset_ids,
                )
                adapter.restart_rows(reset_ids)
                assigned[reset_ids] = reset_clips
                slot_done[reset_ids] = False
                has_prev_vel[reset_ids] = False
                next_clip += reset_count
            if reset_count < int(finished.numel()):
                idle_ids = finished[reset_count:]
                assigned[idle_ids] = -1
                slot_done[idle_ids] = False
                has_prev_vel[idle_ids] = False

            if next_clip >= num_clips and not bool((assigned >= 0).any().item()):
                break

    torch.cuda.synchronize(device)
    free_after, total_mem = torch.cuda.mem_get_info(device)
    eval_s = time.perf_counter() - t_eval_start
    peak_torch_gb = torch.cuda.max_memory_allocated(device) / (1024.0**3)
    used_cuda_gb = (total_mem - free_after) / (1024.0**3)
    peak_vram_gb = max(peak_torch_gb, used_cuda_gb)

    returns = clip_returns[:num_clips].cpu().numpy()
    steps = clip_steps[:num_clips].cpu().numpy()
    failed = (clip_failed_cnt[:num_clips] > 0).cpu().numpy()
    ori_bad = clip_ori_bad_cnt[:num_clips].cpu().numpy()
    clip_mpjpe_m = clip_l_mpjpe_sum[:num_clips].cpu().numpy() / np.maximum(steps, 1)
    clip_sc_steps = clip_sc_cnt[:num_clips].cpu().numpy()
    clip_sc = clip_sc_steps > 0
    clip_lens = motion.clip_len.cpu().numpy()

    max_steps_per_clip = np.maximum(clip_lens - 1, 1)
    max_returns = max_steps_per_clip.astype(np.float64) * float(MAX_STEP_REWARD)
    norm_returns = returns / max_returns

    n_failed = int(failed.sum())
    strict_ok = (~failed) & (ori_bad <= STRICT_ORI_MAX_BAD_STEPS)

    q_vals = np.quantile(norm_returns, [0.0, 0.01, 0.05, 0.10, 0.50, 0.90])
    worst_idx = np.argsort(norm_returns, kind="stable")[: min(10, num_clips)]
    worst10 = [
        {
            "name": str(motion.names[int(i)]),
            "norm_return": round(float(norm_returns[int(i)]), 6),
            "steps": int(steps[int(i)]),
            "clip_len": int(clip_lens[int(i)]),
            "failed": bool(failed[int(i)]),
            "mean_mpjpe_mm": round(float(clip_mpjpe_m[int(i)] * 1000.0), 3),
        }
        for i in worst_idx
    ]
    failed_idx = np.where(failed)[0]
    if failed_idx.size > 0:
        failed_idx = failed_idx[np.argsort(norm_returns[failed_idx], kind="stable")][:250]
    failed_clips_list = [
        {
            "clip_idx": int(i),
            "name": str(motion.names[int(i)]),
            "norm_return": round(float(norm_returns[int(i)]), 6),
            "steps": int(steps[int(i)]),
            "clip_len": int(clip_lens[int(i)]),
            "mean_mpjpe_mm": round(float(clip_mpjpe_m[int(i)] * 1000.0), 3),
            "ori_bad_steps": int(ori_bad[int(i)]),
            "sc_steps": int(clip_sc_steps[int(i)]),
        }
        for i in failed_idx
    ]

    denom_steps = max(float(tot_steps.item()), 1.0)
    denom_acc = max(float(tot_acc_steps.item()), 1.0)
    e_ori_body_rad = float(tot_ori_body.item()) / denom_steps
    e_ori_root_rad = float(tot_ori_root.item()) / denom_steps

    result: dict[str, Any] = {
        "n_clips": int(num_clips),
        "n_failed": n_failed,
        "success_rate_pct": round(100.0 * (1.0 - n_failed / num_clips), 4),
        "strict_success_rate_pct": round(100.0 * float(strict_ok.mean()), 4),
        "alive_frac_pct": round(100.0 * float(steps.sum()) / float(max_steps_per_clip.sum()), 4),
        "self_contact_rate_pct": round(100.0 * float(tot_sc_steps.item()) / denom_steps, 4),
        "self_contact_pairs_per_step": round(float(tot_sc_pairs.item()) / denom_steps, 5),
        "clips_with_self_contact_pct": round(100.0 * float(clip_sc.mean()), 4),
        "norm_return": round(float(norm_returns.mean()), 6),
        "norm_return_framew": round(float(returns.sum() / max_returns.sum()), 6),
        "ret_min": round(float(q_vals[0]), 6),
        "ret_p1": round(float(q_vals[1]), 6),
        "ret_p5": round(float(q_vals[2]), 6),
        "ret_p10": round(float(q_vals[3]), 6),
        "ret_median": round(float(q_vals[4]), 6),
        "ret_p90": round(float(q_vals[5]), 6),
        "worst10_clips": worst10,
        "failed_clips": failed_clips_list,
        "E_g_mpjpe_mm": round(float(tot_g_mpjpe.item()) / denom_steps * 1000.0, 3),
        "E_mpjpe_mm": round(float(tot_l_mpjpe.item()) / denom_steps * 1000.0, 3),
        "jerr_rad": round(float(tot_jerr_l1.item()) / denom_steps, 5),
        "jerr_l2_rad": round(float(tot_jerr_l2.item()) / denom_steps, 5),
        "E_ori_body_rad": round(e_ori_body_rad, 5),
        "E_ori_body_deg": round(math.degrees(e_ori_body_rad), 4),
        "E_ori_root_deg": round(math.degrees(e_ori_root_rad), 4),
        "E_vel_mps": round(float(tot_vel.item()) / denom_steps, 5),
        "E_acc_mps2": round(float(tot_acc.item()) / denom_acc, 5),
        "action_rate": round(float(tot_act_rate.item()) / denom_steps, 5),
        "joint_limit_viol_rate_pct": round(100.0 * float(tot_jlim_viol.item()) / denom_steps, 4),
        "torque_sat_rate_pct": round(100.0 * float(tot_torque_sat.item()) / denom_steps, 4),
        "eval_s": round(eval_s, 3),
        "peak_vram_gb": round(peak_vram_gb, 3),
        "policy_type": adapter.policy_type,
        "policy_mode": adapter.policy_mode,
        "resolved_policy_mode": adapter.resolved_policy_mode,
        "actor_key": adapter.actor_key,
        "deployable_verified": adapter.deployable_verified,
        "uses_residual_action": adapter.uses_residual_action,
        "self_collision_physics": bool(self_collision_physics),
        "self_contact_probe_enabled": bool(enable_self_contact_probe),
        "num_envs": num_envs,
        "refill_every": int(refill_every),
        "total_active_steps": int(round(denom_steps)),
        "vector_steps": int(step_idx),
    }

    per_clip = {
        motion.names[i]: {
            "norm_return": round(float(norm_returns[i]), 6),
            "steps": int(steps[i]),
            "clip_len": int(clip_lens[i]),
            "failed": bool(failed[i]),
            "strict_success": bool(strict_ok[i]),
            "ori_bad_steps": int(ori_bad[i]),
            "mean_mpjpe_mm": round(float(clip_mpjpe_m[i] * 1000.0), 3),
            "has_self_contact": bool(clip_sc[i]),
        }
        for i in range(num_clips)
    }
    return result, per_clip


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        tmp_path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        os.replace(tmp_path, path)
    finally:
        tmp_path.unlink(missing_ok=True)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Standalone strict deterministic MuJoCo-Warp evaluator for MimicDuo checkpoints."
    )
    ap.add_argument("--method", default="mimicduo", choices=METHODS)
    ap.add_argument("--ckpt", required=True, type=Path, help="MimicDuo checkpoint file (.pt)")
    ap.add_argument("--dataset", default="bones_seed", choices=DATASETS)
    ap.add_argument(
        "--motion-pt",
        default=None,
        help="Explicit compact .pt library or LAFAN1 CSV directory (overrides --dataset)",
    )
    ap.add_argument(
        "--subset",
        type=int,
        default=0,
        help="0 = ALL clips; >0 = deterministic length-stratified subset of N clips",
    )
    ap.add_argument(
        "--num-envs",
        type=int,
        default=8192,
        help="Max parallel MuJoCo-Warp envs (auto-capped to min(num_envs, num_clips))",
    )
    ap.add_argument("--policy-mode", default="ema", choices=("ema", "online"))
    ap.add_argument(
        "--refill-every",
        type=int,
        default=0,
        help="Clip-recycling check cadence in steps (0 = auto: 1 for <=256 clips, 10 for >256)",
    )
    ap.add_argument("--out", "--out-json", dest="out", type=Path, default=None, help="Output JSON path")
    ap.add_argument("--save-per-clip", action="store_true", help="Include full per_clip dict in JSON")
    ap.add_argument("--residual-action", dest="residual_action", action="store_true", default=None)
    ap.add_argument("--no-residual-action", dest="residual_action", action="store_false")
    ap.add_argument(
        "--self-collision-physics",
        action="store_true",
        default=False,
        help="Enable live robot-vs-robot self-collision forces inside MuJoCo-Warp (scON)",
    )
    ap.add_argument(
        "--no-self-contact-probe",
        action="store_true",
        default=False,
        help="Disable GPU self-contact probe",
    )
    ap.add_argument("--compile", dest="compile", action="store_true", default=None)
    ap.add_argument("--no-compile", dest="compile", action="store_false")
    ap.add_argument("--allow-non-deployable", action="store_true", default=False)
    ap.add_argument("--device", default="cuda:0")
    return ap


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    t_total = time.perf_counter()
    ckpt_path = args.ckpt.resolve()
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    temp_files: list[Path] = []
    env: MJWarpG1EvalEnv | None = None
    try:
        motion_files, num_clips = resolve_motion_files(args.dataset, args.motion_pt, int(args.subset), temp_files)
        num_envs = min(int(args.num_envs), num_clips)
        if num_envs <= 0:
            raise ValueError(f"Invalid num_envs={num_envs} for num_clips={num_clips}")

        compile_mdp = True if args.compile is None else bool(args.compile)
        refill_every = (1 if num_clips <= 256 else 10) if args.refill_every <= 0 else int(args.refill_every)

        env, scene_xml = build_eval_env(
            motion_files,
            num_envs,
            method=args.method,
            ckpt_path=ckpt_path,
            device_str=args.device,
            compile_mdp=compile_mdp,
            self_collision_physics=args.self_collision_physics,
            temp_files=temp_files,
        )
        adapter = build_adapter(
            env,
            args.method,
            ckpt_path,
            args.policy_mode,
            env.device,
            residual_action_override=args.residual_action,
            allow_non_deployable=args.allow_non_deployable,
        )

        result, per_clip = run_unified_evaluation(
            env,
            adapter,
            scene_xml,
            refill_every=refill_every,
            self_collision_physics=args.self_collision_physics,
            enable_self_contact_probe=not args.no_self_contact_probe,
        )
        result["method"] = args.method
        result["dataset"] = args.dataset if args.motion_pt is None else str(args.motion_pt)
        result["subset"] = int(args.subset)
        result["ckpt"] = str(ckpt_path)
        result["total_s"] = round(time.perf_counter() - t_total, 3)

        if args.save_per_clip:
            result["per_clip"] = per_clip

        if args.out is not None:
            _atomic_write_json(args.out.resolve(), result)

        summary = {k: v for k, v in result.items() if k != "per_clip"}
        print(json.dumps(summary, indent=2), flush=True)
    finally:
        if env is not None:
            env.close()
        for tf in temp_files:
            tf.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
