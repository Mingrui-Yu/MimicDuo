#!/usr/bin/env bash
# Unified Paper-Aligned Evaluation Suite for MimicDuo Checkpoints (MuJoCo-Warp & MotrixGrad)
#
# Suites & Physics Settings (see docs/EVALUATION.md):
#   1. MuJoCo-Warp BONES-SEED 129,514 (scON:  primary benchmark with body self-collision forces; default 8,192 envs on 32 GB GPUs)
#   2. MuJoCo-Warp BONES-SEED 129,514 (scOFF: supplementary benchmark with passive self-contact probe; default 10,240 envs)
#   3. MotrixGrad BONES-SEED 129,514  (cross-simulator agreement + passive self-contact probe; default 16,384 envs)
#   4. Optional LAFAN1 zero-shot transfer (40 long motions, RUN_LAFAN1=1 with LAFAN1_DIR; default LAFAN1_SC_PHYSICS=0 matching paper Table 5, set 1 for scON)
#   5. Optional External Push Robustness on MuJoCo-Warp scOFF (RUN_PUSH=1; 2,048 clips, stateless SplitMix64 table)
#
# Usage:
#   BONES_PT=/path/to/bones_seed_129514_compact.pt \
#   CKPT=runs/mimicduo_s0/ckpt/ckpt_035000.pt \
#   OUT_DIR=eval_out/mimicduo_s0_35k \
#   SAVE_PER_CLIP=1 \
#   RUN_LAFAN1=1 \
#   LAFAN1_DIR=/path/to/lafan1_g1_csv_dir \
#   RUN_PUSH=1 \
#     bash configs/eval.sh
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
UV_RUN="${UV_RUN:-uv run}"
read -r -a UV_CMD <<< "$UV_RUN"
CKPT="${CKPT:?Set CKPT=/path/to/ckpt.pt}"
BONES_PT="${BONES_PT:-}"
OUT_DIR="${OUT_DIR:-$ROOT/eval_out}"
METHOD="${METHOD:-mimicduo}"
POLICY_MODE="${POLICY_MODE:-ema}"
DEVICE="${DEVICE:-cuda:0}"
NUM_ENVS="${NUM_ENVS:-}"
SCON_NUM_ENVS="${SCON_NUM_ENVS:-${NUM_ENVS:-8192}}"
SCOFF_NUM_ENVS="${SCOFF_NUM_ENVS:-${NUM_ENVS:-10240}}"
MOTRIXGRAD_NUM_ENVS="${MOTRIXGRAD_NUM_ENVS:-${NUM_ENVS:-16384}}"
LAFAN1_NUM_ENVS="${LAFAN1_NUM_ENVS:-40}"
SAVE_PER_CLIP="${SAVE_PER_CLIP:-0}"
RUN_LAFAN1="${RUN_LAFAN1:-0}"
LAFAN1_SC_PHYSICS="${LAFAN1_SC_PHYSICS:-0}"
LAFAN1_DIR="${LAFAN1_DIR:-}"
RUN_PUSH="${RUN_PUSH:-0}"
PUSH_SUBSET="${PUSH_SUBSET:-2048}"
PUSH_NUM_ENVS="${PUSH_NUM_ENVS:-512}"
PUSH_SEED="${PUSH_SEED:-0}"

export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
cd "$ROOT"

# Check optional-suite inputs before the long full-library evaluations
if [[ "$RUN_LAFAN1" == "1" ]] && ! compgen -G "${LAFAN1_DIR:-/nonexistent}/*.csv" > /dev/null; then
  echo "ERROR: RUN_LAFAN1=1 requires LAFAN1_DIR=/path/to/lafan1_g1_csv_dir containing *.csv files (got '$LAFAN1_DIR')." >&2
  echo "       See docs/EVALUATION.md for the download command, or unset RUN_LAFAN1." >&2
  exit 2
fi
mkdir -p "$OUT_DIR"

BONES_ARG=()
if [[ -n "$BONES_PT" ]]; then
  BONES_ARG=(--motion-pt "$BONES_PT")
fi

PER_CLIP_ARG=()
if [[ "$SAVE_PER_CLIP" == "1" ]]; then
  PER_CLIP_ARG=(--save-per-clip)
fi

echo "=== [1/3] MuJoCo-Warp BONES-SEED 129,514 (scON, primary, num_envs=$SCON_NUM_ENVS, save_per_clip=$SAVE_PER_CLIP) ==="
"${UV_CMD[@]}" scripts/eval_bones_unified.py \
  --method "$METHOD" --ckpt "$CKPT" --dataset bones_seed "${BONES_ARG[@]}" \
  --policy-mode "$POLICY_MODE" --num-envs "$SCON_NUM_ENVS" --device "$DEVICE" \
  --self-collision-physics "${PER_CLIP_ARG[@]}" \
  --out "$OUT_DIR/bones_seed_mjwarp_scON.json"

echo "=== [2/3] MuJoCo-Warp BONES-SEED 129,514 (scOFF, supplementary, num_envs=$SCOFF_NUM_ENVS, save_per_clip=$SAVE_PER_CLIP) ==="
"${UV_CMD[@]}" scripts/eval_bones_unified.py \
  --method "$METHOD" --ckpt "$CKPT" --dataset bones_seed "${BONES_ARG[@]}" \
  --policy-mode "$POLICY_MODE" --num-envs "$SCOFF_NUM_ENVS" --device "$DEVICE" \
  "${PER_CLIP_ARG[@]}" \
  --out "$OUT_DIR/bones_seed_mjwarp_scOFF.json"

echo "=== [3/3] MotrixGrad BONES-SEED 129,514 (cross-simulator agreement, num_envs=$MOTRIXGRAD_NUM_ENVS, save_per_clip=$SAVE_PER_CLIP) ==="
"${UV_CMD[@]}" scripts/eval_bones_motrixgrad.py \
  --method "$METHOD" --ckpt "$CKPT" --dataset bones_seed "${BONES_ARG[@]}" \
  --policy-mode "$POLICY_MODE" --num-envs "$MOTRIXGRAD_NUM_ENVS" --device "$DEVICE" \
  "${PER_CLIP_ARG[@]}" \
  --out "$OUT_DIR/bones_seed_motrixgrad.json"

if [[ "$RUN_LAFAN1" == "1" ]]; then
  LAFAN1_SC_ARG=()
  LAFAN1_SC_TAG="scOFF"
  if [[ "$LAFAN1_SC_PHYSICS" == "1" ]]; then
    LAFAN1_SC_ARG=(--self-collision-physics)
    LAFAN1_SC_TAG="scON"
  fi
  echo "=== [Optional] Zero-Shot LAFAN1 (40 long motions, MuJoCo-Warp $LAFAN1_SC_TAG, num_envs=$LAFAN1_NUM_ENVS) ==="
  "${UV_CMD[@]}" scripts/eval_bones_unified.py \
    --method "$METHOD" --ckpt "$CKPT" --dataset lafan1 --motion-pt "$LAFAN1_DIR" \
    --policy-mode "$POLICY_MODE" --num-envs "$LAFAN1_NUM_ENVS" --device "$DEVICE" \
    "${LAFAN1_SC_ARG[@]}" "${PER_CLIP_ARG[@]}" \
    --out "$OUT_DIR/ood_lafan1_mjwarp_${LAFAN1_SC_TAG}.json"
fi

if [[ "$RUN_PUSH" == "1" ]]; then
  echo "=== [Optional] External Push Robustness (MuJoCo-Warp scOFF, subset=$PUSH_SUBSET clips, num_envs=$PUSH_NUM_ENVS, seed=$PUSH_SEED) ==="
  "${UV_CMD[@]}" scripts/eval_push_robustness.py \
    --method "$METHOD" --ckpt "$CKPT" --dataset bones_seed "${BONES_ARG[@]}" \
    --subset "$PUSH_SUBSET" --num-envs "$PUSH_NUM_ENVS" \
    --policy-mode "$POLICY_MODE" --seed "$PUSH_SEED" --device "$DEVICE" \
    --out "$OUT_DIR/push_robustness_mjwarp_scOFF.json"
fi

echo "All evaluations completed -> $OUT_DIR"
