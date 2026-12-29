#!/usr/bin/env python3
"""Exact Paired Sim2Sim Gap Evaluator: MotrixGrad (4x5ms) vs Standalone MuJoCo-Warp (4x5ms).

Supports TWO modes (both 100% standalone with zero external framework dependencies):
  1. Offline JSON-Pair Analyzer (matches docs/EVALUATION.md):
       uv run scripts/eval_sim2sim_gap.py \
         --motrixgrad-json eval_out/bones_seed_motrixgrad.json \
         --mjwarp-json eval_out/bones_seed_mjwarp_scON.json \
         --out eval_out/sim2sim_gap.json
  2. Live Paired Rollout Mode:
       uv run scripts/eval_sim2sim_gap.py \
         --method mimicduo --ckpt runs/mimicduo_s0/ckpt/ckpt_035000.pt \
         --motion-pt /path/to/bones_seed_129514_compact.pt \
         --subset 2048 --num-envs 2048 --out eval_out/sim2sim_live.json

Reports paired aggregate metrics, exact (MuJoCo-Warp - MotrixGrad) deltas, per-clip Pearson r,
MAE, and failure-agreement confusion counts across all paired clips.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


DELTA_KEYS = [
    "norm_return",
    "success_rate_pct",
    "strict_success_rate_pct",
    "alive_frac_pct",
    "E_mpjpe_mm",
    "E_g_mpjpe_mm",
    "jerr_rad",
    "E_ori_body_deg",
    "E_ori_root_deg",
    "action_rate",
]


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".sim2sim_", suffix=".tmp", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2, allow_nan=False)
            fh.write("\n")
        tmp_path.replace(path)
    finally:
        tmp_path.unlink(missing_ok=True)


def compare_eval_jsons(motrixgrad_json: Path, mjwarp_json: Path) -> dict[str, Any]:
    """Compare two already-evaluated JSON files (from eval_bones_motrixgrad.py & eval_bones_unified.py)."""
    g1_res = json.loads(motrixgrad_json.read_text(encoding="utf-8"))
    mjw_res = json.loads(mjwarp_json.read_text(encoding="utf-8"))

    present_keys = [k for k in DELTA_KEYS if k in g1_res and k in mjw_res]
    delta = {k: round(float(mjw_res[k]) - float(g1_res[k]), 5) for k in present_keys}

    g1_pc = g1_res.get("per_clip")
    mjw_pc = mjw_res.get("per_clip")
    paired_stats: dict[str, Any] = {}
    if isinstance(g1_pc, dict) and isinstance(mjw_pc, dict):
        names = sorted(set(g1_pc.keys()) & set(mjw_pc.keys()))
        if names:
            r_g1 = np.array([float(g1_pc[k]["norm_return"]) for k in names], dtype=np.float64)
            r_mjw = np.array([float(mjw_pc[k]["norm_return"]) for k in names], dtype=np.float64)
            f_g1 = np.array([bool(g1_pc[k]["failed"]) for k in names], dtype=bool)
            f_mjw = np.array([bool(mjw_pc[k]["failed"]) for k in names], dtype=bool)
            pearson = float(np.corrcoef(r_g1, r_mjw)[0, 1]) if (r_g1.std() > 1e-12 and r_mjw.std() > 1e-12) else 1.0
            diff = r_mjw - r_g1
            paired_stats = {
                "n_paired_clips": int(len(names)),
                "pearson_r_norm_return": round(pearson, 5),
                "mean_clip_return_diff_mjw_minus_g1": round(float(diff.mean()), 6),
                "mean_abs_clip_return_diff": round(float(np.abs(diff).mean()), 6),
                "rmse_clip_return_diff": round(float(np.sqrt(np.mean(diff * diff))), 6),
                "both_pass_clips": int((~f_g1 & ~f_mjw).sum()),
                "only_mjwarp_fail_clips": int((~f_g1 & f_mjw).sum()),
                "only_g1cuda_fail_clips": int((f_g1 & ~f_mjw).sum()),
                "both_fail_clips": int((f_g1 & f_mjw).sum()),
            }
            if "strict_success" in g1_pc[names[0]] and "strict_success" in mjw_pc[names[0]]:
                s_g1 = np.array([bool(g1_pc[k]["strict_success"]) for k in names], dtype=bool)
                s_mjw = np.array([bool(mjw_pc[k]["strict_success"]) for k in names], dtype=bool)
                paired_stats["both_strict_pass_clips"] = int((s_g1 & s_mjw).sum())
                paired_stats["only_mjwarp_strict_nonpass_clips"] = int((s_g1 & ~s_mjw).sum())
                paired_stats["only_g1cuda_strict_nonpass_clips"] = int((~s_g1 & s_mjw).sum())
                paired_stats["both_strict_nonpass_clips"] = int((~s_g1 & ~s_mjw).sum())

    summary_keys = present_keys + ["n_clips", "n_failed", "eval_s", "ret_p1", "ret_p5", "ret_median", "self_contact_rate_pct"]
    return {
        "mode": "offline_json_pair",
        "motrixgrad_json": str(motrixgrad_json.resolve()),
        "mjwarp_json": str(mjwarp_json.resolve()),
        "method": mjw_res.get("method", g1_res.get("method")),
        "ckpt": mjw_res.get("ckpt", g1_res.get("ckpt")),
        "policy_mode": mjw_res.get("policy_mode", g1_res.get("policy_mode")),
        "mjwarp_self_collision_physics": bool(mjw_res.get("self_collision_physics", False)),
        "g1cuda": {k: g1_res[k] for k in summary_keys if k in g1_res},
        "mjwarp": {k: mjw_res[k] for k in summary_keys if k in mjw_res},
        "delta_mjwarp_minus_g1cuda": delta,
        "paired_stats": paired_stats,
    }


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    # Offline JSON-pair comparison mode (matches docs/EVALUATION.md)
    ap.add_argument(
        "--motrixgrad-json",
        "--g1cuda-json",
        dest="motrixgrad_json",
        type=Path,
        default=None,
        help="Pre-evaluated MotrixGrad JSON (offline pair mode)",
    )
    ap.add_argument("--mjwarp-json", type=Path, default=None, help="Pre-evaluated MuJoCo-Warp JSON (offline pair mode)")
    # Live paired rollout mode
    ap.add_argument("--method", default="mimicduo", help="Policy method for live rollout mode (e.g. mimicduo, symsapo)")
    ap.add_argument("--ckpt", type=Path, default=None, help="Checkpoint path for live rollout mode")
    ap.add_argument("--dataset", default="bones_seed")
    ap.add_argument("--motion-pt", default=None)
    ap.add_argument("--subset", type=int, default=2048)
    ap.add_argument("--num-envs", type=int, default=2048)
    ap.add_argument("--policy-mode", default="ema", choices=("ema", "online"))
    ap.add_argument("--self-collision-physics", action="store_true", default=False)
    ap.add_argument("--g1-dt", type=float, default=0.005)
    ap.add_argument("--g1-substeps", type=int, default=4)
    ap.add_argument("--g1-max-iters", type=int, default=12)
    from mimicduo.data.motion import DEFAULT_BAKED_MODEL

    ap.add_argument(
        "--g1-model",
        type=Path,
        default=DEFAULT_BAKED_MODEL,
        help="Baked MotrixGrad model binary (default: motrixgrad bundled g1_supermimic.bin)",
    )
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", type=Path, required=True)
    return ap


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)

    # Mode 1: Offline JSON-pair analyzer (no GPU required)
    if args.motrixgrad_json is not None or args.mjwarp_json is not None:
        if args.motrixgrad_json is None or args.mjwarp_json is None:
            raise SystemExit("Offline pair mode requires BOTH --motrixgrad-json and --mjwarp-json.")
        payload = compare_eval_jsons(args.motrixgrad_json, args.mjwarp_json)
        _write_json_atomic(args.out.resolve(), payload)
        ps = payload.get("paired_stats", {})
        d = payload["delta_mjwarp_minus_g1cuda"]
        print(
            f"[SIM2SIM OFFLINE] paired={ps.get('n_paired_clips', 'N/A')} "
            f"dRet={d.get('norm_return', 0.0):+.5f} dMPJPE={d.get('E_mpjpe_mm', 0.0):+.3f}mm "
            f"r={ps.get('pearson_r_norm_return', 'N/A')} -> {args.out}",
            flush=True,
        )
        return

    # Mode 2: Live paired rollout mode (MotrixGrad + Standalone MuJoCo-Warp)
    if not args.method or args.ckpt is None:
        raise SystemExit("Provide either (--motrixgrad-json AND --mjwarp-json) OR (--method AND --ckpt).")

    from mimicduo.data.bones_motion import BonesMotionLibGPU
    from mimicduo.data.motion import G1RobotConst
    from scripts.eval_bones_motrixgrad import (
        MimicDuoEvalAdapter as MotrixGradAdapter,
        run_motrixgrad_evaluation,
    )
    from scripts.eval_bones_unified import (
        METHODS,
        build_adapter,
        build_eval_env,
        resolve_motion_files,
        run_unified_evaluation,
    )

    if args.method not in METHODS:
        raise SystemExit(f"Unsupported --method {args.method!r}; choices: {METHODS}")

    temp_files: list[Path] = []
    env = None
    try:
        motion_files, num_clips = resolve_motion_files(args.dataset, args.motion_pt, args.subset, temp_files)
        if len(motion_files) != 1 or not str(motion_files[0]).endswith(".pt"):
            raise SystemExit("Live paired sim2sim rollout requires a compact .pt motion library.")
        subset_pt = Path(motion_files[0]).resolve()
        num_envs = min(int(args.num_envs), num_clips)
        refill_every = 10 if num_clips > 256 else 1
        device = torch.device(args.device)
        torch.cuda.set_device(device)
        ckpt_path = args.ckpt.resolve()
        g1_model_path = args.g1_model.resolve()

        # 1. Native MotrixGrad evaluation on the exact resolved subset
        mlib = BonesMotionLibGPU(str(subset_pt), device=device)
        mlib.wait_ref_ready()
        robot = G1RobotConst(device=device, model_path=g1_model_path)
        mg_adapter = MotrixGradAdapter(mlib, robot, num_envs, ckpt_path, args.method, args.policy_mode, device)
        g1_res, g1_pc = run_motrixgrad_evaluation(
            mlib,
            robot,
            mg_adapter,
            clip_indices=np.arange(num_clips, dtype=np.int64),
            num_envs=num_envs,
            device=device,
            g1_model=g1_model_path,
            dt=args.g1_dt,
            substeps=args.g1_substeps,
            max_iters=args.g1_max_iters,
            refill_every=refill_every,
            enable_self_contact_probe=False,
        )
        del mlib, robot, mg_adapter
        torch.cuda.empty_cache()

        # 2. Standalone MuJoCo-Warp evaluation on the exact same resolved subset
        env, scene_xml = build_eval_env(
            [str(subset_pt)],
            num_envs,
            method=args.method,
            ckpt_path=ckpt_path,
            device_str=args.device,
            compile_mdp=True,
            self_collision_physics=args.self_collision_physics,
            temp_files=temp_files,
        )
        mjw_adapter = build_adapter(env, args.method, ckpt_path, args.policy_mode, env.device)
        mjw_res, mjw_pc = run_unified_evaluation(
            env,
            mjw_adapter,
            scene_xml,
            refill_every=refill_every,
            self_collision_physics=args.self_collision_physics,
            enable_self_contact_probe=False,
        )

        names = sorted(set(g1_pc.keys()) & set(mjw_pc.keys()))
        r_g1 = np.array([g1_pc[k]["norm_return"] for k in names], dtype=np.float64)
        r_mjw = np.array([mjw_pc[k]["norm_return"] for k in names], dtype=np.float64)
        f_g1 = np.array([g1_pc[k]["failed"] for k in names], dtype=bool)
        f_mjw = np.array([mjw_pc[k]["failed"] for k in names], dtype=bool)
        pearson = float(np.corrcoef(r_g1, r_mjw)[0, 1]) if (r_g1.std() > 1e-12 and r_mjw.std() > 1e-12) else 1.0

        delta = {k: round(float(mjw_res[k]) - float(g1_res[k]), 5) for k in DELTA_KEYS}
        payload = {
            "mode": "live_paired_rollout",
            "method": args.method,
            "ckpt": str(ckpt_path),
            "policy_mode": args.policy_mode,
            "dataset": args.dataset,
            "subset": int(num_clips),
            "mjwarp_self_collision_physics": bool(args.self_collision_physics),
            "g1_model": str(g1_model_path),
            "g1cuda": {k: g1_res[k] for k in DELTA_KEYS + ["n_failed", "eval_s", "ret_p1", "ret_p5", "ret_median"]},
            "mjwarp": {k: mjw_res[k] for k in DELTA_KEYS + ["n_failed", "eval_s", "ret_p1", "ret_p5", "ret_median"]},
            "delta_mjwarp_minus_g1cuda": delta,
            "paired_stats": {
                "n_paired_clips": int(len(names)),
                "pearson_r_norm_return": round(pearson, 5),
                "mean_abs_clip_return_diff": round(float(np.abs(r_mjw - r_g1).mean()), 6),
                "both_pass_clips": int((~f_g1 & ~f_mjw).sum()),
                "only_mjwarp_fail_clips": int((~f_g1 & f_mjw).sum()),
                "only_g1cuda_fail_clips": int((f_g1 & ~f_mjw).sum()),
                "both_fail_clips": int((f_g1 & f_mjw).sum()),
            },
        }
        _write_json_atomic(args.out.resolve(), payload)
        print(
            f"[SIM2SIM {args.method}] N={num_clips} | "
            f"MotrixGrad ret={g1_res['norm_return']:.4f} fail={g1_res['n_failed']} mpjpe={g1_res['E_mpjpe_mm']:.1f}mm Eg={g1_res['E_g_mpjpe_mm']:.1f}mm | "
            f"MJWarp ret={mjw_res['norm_return']:.4f} fail={mjw_res['n_failed']} mpjpe={mjw_res['E_mpjpe_mm']:.1f}mm Eg={mjw_res['E_g_mpjpe_mm']:.1f}mm | "
            f"dRet={delta['norm_return']:+.4f} r={pearson:.4f}",
            flush=True,
        )
    finally:
        if env is not None:
            env.close()
        for tf in temp_files:
            tf.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
