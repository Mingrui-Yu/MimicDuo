#!/usr/bin/env python3
"""External Push-Perturbation Robustness Evaluator on MuJoCo-Warp.

Evaluates deployable MimicDuo policy checkpoints under identical deterministic MuJoCo-Warp physics
(`self_collision_physics=False`) with periodic root velocity impulses:
  - clean:       no external push (control)
  - light_push:  every 125 steps (2.5 s), root lin vel += U(-0.5, 0.5) m/s, root ang vel += U(-1.0, 1.0) rad/s
  - strong_push: every 125 steps (2.5 s), root lin vel += U(-1.0, 1.0) m/s, root ang vel += U(-2.0, 2.0) rad/s

Perturbations are generated from a stateless deterministic SplitMix64 table (`mimicduo.data.push_table`)
keyed strictly by `(eval_seed, clip_id, push_idx, profile_name)` so every shared `(clip_id, step)` prefix
receives the bit-exact same impulse regardless of `num_envs`, clip scheduling order, or early terminations.

Usage:
    uv run scripts/eval_push_robustness.py \
        --method mimicduo --ckpt runs/mimicduo_s0/ckpt/ckpt_035000.pt \
        --dataset bones_seed --motion-pt /path/to/bones_seed_129514_compact.pt \
        --subset 2048 --num-envs 512 --out eval_out/push_robustness.json
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from mimicduo.data.bones_motion import compute_names_sha256
from mimicduo.data.motion import G1_NU as NUM_JOINTS, MAX_REWARD as MAX_STEP_REWARD
from mimicduo.data.push_table import PUSH_PROFILES, generate_clip_push_table, lookup_clip_push

__all__ = [
    "PUSH_PROFILES",
    "generate_clip_push_table",
    "lookup_clip_push",
    "run_push_profile",
]


@torch.inference_mode()
def run_push_profile(
    env: Any,
    adapter: Any,
    *,
    profile_name: str,
    lin_mag: float,
    ang_mag: float,
    push_every: int,
    seed: int,
) -> dict[str, Any]:
    device = env.device
    mdp = env.mdp
    motion = env.motion
    num_clips = len(motion.names)
    num_envs = int(env.num_envs)
    qvel_t = env.qvel_t

    max_len = int(motion.clip_len.max().item()) if num_clips > 0 else 0
    max_pushes = max((max_len // int(push_every)) + 1, 1) if int(push_every) > 0 else 0
    dv_table, dw_table, push_table_sha256 = generate_clip_push_table(
        num_clips,
        max_pushes,
        seed=int(seed),
        profile_name=str(profile_name),
        lin_mag=float(lin_mag),
        ang_mag=float(ang_mag),
        device=device,
    )

    clip_order = motion.clip_len.argsort(descending=True, stable=True).to(device)
    ordered_starts = motion.clip_start[clip_order].clone()
    assigned = clip_order[:num_envs].clone()
    next_clip = num_envs

    state_cur, f_cur = env.reset_to_frames(ordered_starts[:num_envs].clone())
    adapter.restart()

    S = num_clips + 1
    sink = torch.full((num_envs,), num_clips, dtype=torch.long, device=device)
    clip_returns = torch.zeros(S, dtype=torch.float64, device=device)
    clip_steps = torch.zeros(S, dtype=torch.int64, device=device)
    clip_failed = torch.zeros(S, dtype=torch.int64, device=device)
    env_ep_step = torch.zeros((num_envs,), dtype=torch.int64, device=device)
    slot_done = torch.zeros((num_envs,), dtype=torch.bool, device=device)
    zeros_action = torch.zeros((num_envs, NUM_JOINTS), dtype=torch.float32, device=device)

    torch.cuda.synchronize(device)
    t0 = time.perf_counter()
    pushes_applied = 0
    while True:
        active = (assigned >= 0) & (~slot_done)
        if not bool(active.any().item()):
            break

        act = adapter.act(state_cur, f_cur)
        act = torch.where(active.unsqueeze(-1), act, zeros_action)

        # Apply stateless deterministic per-(seed, clip_id, push_idx, profile_name) root velocity impulse
        # right before physics integration — bit-exact across num_envs, scheduling order, & early terminations.
        if (lin_mag > 0.0 or ang_mag > 0.0) and push_every > 0:
            due = active & (env_ep_step > 0) & ((env_ep_step % push_every) == 0)
            if bool(due.any().item()):
                due_ids = due.nonzero(as_tuple=False).flatten()
                pushes_applied += int(due_ids.numel())
                dv, dw = lookup_clip_push(
                    dv_table,
                    dw_table,
                    assigned[due_ids],
                    env_ep_step[due_ids],
                    push_every,
                )
                qvel_t[due_ids, 0:3] += dv
                qvel_t[due_ids, 3:6] += dw

        tr = env.step(act)
        state_cur, f_cur = tr["state1"], tr["f1"]
        rew = mdp.reward(state_cur, f_cur, tr["a"], tr["a_prev"])
        rew = torch.where(tr["nonfinite"], torch.zeros_like(rew), torch.nan_to_num(rew, nan=0.0))

        active_f64 = active.to(torch.float64)
        active_i64 = active.to(torch.int64)
        slot_clip = torch.where(active, assigned, sink)
        clip_returns.index_add_(0, slot_clip, rew.to(torch.float64) * active_f64)
        clip_steps.index_add_(0, slot_clip, active_i64)
        clip_failed.index_add_(0, slot_clip, (tr["term"] & active).to(torch.int64))
        env_ep_step.add_(active_i64)

        slot_done.logical_or_(tr["done"] & active)
        finished = slot_done.nonzero(as_tuple=False).flatten()
        if finished.numel() > 0:
            take = min(int(finished.numel()), num_clips - next_clip)
            if take > 0:
                rids = finished[:take]
                rclips = clip_order[next_clip : next_clip + take]
                state_cur, f_cur = env.reset_to_frames(
                    ordered_starts[next_clip : next_clip + take],
                    env_ids=rids,
                )
                adapter.restart_rows(rids)
                assigned[rids] = rclips
                slot_done[rids] = False
                env_ep_step[rids] = 0
                next_clip += take
            if take < int(finished.numel()):
                idle = finished[take:]
                assigned[idle] = -1
                slot_done[idle] = False
                env_ep_step[idle] = 0

    torch.cuda.synchronize(device)
    returns = clip_returns[:num_clips].cpu().numpy()
    steps = clip_steps[:num_clips].cpu().numpy()
    failed = (clip_failed[:num_clips] > 0).cpu().numpy()
    lens = motion.clip_len.cpu().numpy()
    max_ret = np.maximum(lens - 1, 1) * float(MAX_STEP_REWARD)
    norm_ret = returns / max_ret
    return {
        "profile_name": str(profile_name),
        "num_clips": int(num_clips),
        "num_envs": int(num_envs),
        "self_collision_physics": False,
        "lin_mag": float(lin_mag),
        "ang_mag": float(ang_mag),
        "push_every": int(push_every),
        "max_pushes_per_clip": int(max_pushes),
        "push_table_sha256": push_table_sha256,
        "pushes_applied": int(pushes_applied),
        "sr": float((~failed).mean()),
        "n_failed": int(failed.sum()),
        "mean_norm_return": float(norm_ret.mean()),
        "mean_completion": float((steps / np.maximum(lens - 1, 1)).mean()),
        "eval_s": round(time.perf_counter() - t0, 2),
    }


def main() -> None:
    from scripts.eval_bones_unified import (
        DATASETS,
        METHODS,
        _atomic_write_json,
        build_adapter,
        build_eval_env,
        resolve_motion_files,
    )

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--method", default="mimicduo", choices=METHODS)
    ap.add_argument("--ckpt", required=True, type=Path)
    ap.add_argument("--dataset", default="bones_seed", choices=DATASETS)
    ap.add_argument("--motion-pt", default=None)
    ap.add_argument(
        "--subset",
        type=int,
        default=2048,
        help="Number of clips to evaluate (default: 2048; distinct from --num-envs)",
    )
    ap.add_argument(
        "--num-envs",
        type=int,
        default=512,
        help="Parallel MuJoCo-Warp envs (default: 512; perturbations are invariant to --num-envs)",
    )
    ap.add_argument("--policy-mode", default="ema", choices=("ema", "online"))
    ap.add_argument(
        "--profiles",
        nargs="+",
        default=["clean", "light_push", "strong_push"],
        choices=tuple(PUSH_PROFILES),
    )
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()

    temp_files: list[Path] = []
    env = None
    try:
        motion_files, n_clips = resolve_motion_files(args.dataset, args.motion_pt, args.subset, temp_files)
        eff_envs = min(int(args.num_envs), n_clips)
        env, _ = build_eval_env(
            motion_files,
            eff_envs,
            method=args.method,
            ckpt_path=args.ckpt,
            device_str=args.device,
            compile_mdp=False,
            self_collision_physics=False,
            temp_files=temp_files,
        )
        adapter = build_adapter(env, args.method, args.ckpt, args.policy_mode, env.device)
        clip_names_sha256 = compute_names_sha256(list(env.motion.names))
        results: dict[str, Any] = {
            "method": args.method,
            "ckpt": str(args.ckpt.resolve()),
            "dataset": args.dataset if args.motion_pt is None else str(args.motion_pt),
            "subset": int(args.subset),
            "num_clips": int(n_clips),
            "num_envs": int(eff_envs),
            "policy_mode": args.policy_mode,
            "resolved_policy_mode": adapter.resolved_policy_mode,
            "seed": int(args.seed),
            "self_collision_physics": False,
            "clip_names_sha256": clip_names_sha256,
            "profiles": {},
        }
        for pname in args.profiles:
            lin_mag, ang_mag, push_every = PUSH_PROFILES[pname]
            prof_res = run_push_profile(
                env,
                adapter,
                profile_name=pname,
                lin_mag=lin_mag,
                ang_mag=ang_mag,
                push_every=push_every,
                seed=args.seed,
            )
            results["profiles"][pname] = prof_res
            print(
                f"[PUSH {pname:11s}] clips={n_clips} envs={eff_envs} SR={prof_res['sr']*100:.2f}% "
                f"fail={prof_res['n_failed']} ret={prof_res['mean_norm_return']:.5f} "
                f"pushes={prof_res['pushes_applied']} ({prof_res['eval_s']:.1f}s)",
                flush=True,
            )
        _atomic_write_json(args.out.resolve(), results)
        print(f"Saved -> {args.out.resolve()}", flush=True)
    finally:
        if env is not None:
            env.close()
        for tf in temp_files:
            tf.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
