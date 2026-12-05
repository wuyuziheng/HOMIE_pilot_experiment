#!/usr/bin/env bash
set -euo pipefail

# Render an already recorded gait_eval dataset.  This path never imports
# Isaac Gym or torch, and is therefore the preferred no-GPU video entry point.
if [[ $# -ne 4 ]]; then
  echo "Usage: $0 METHOD SPLIT RAW_DIR OUTPUT_DIR" >&2
  echo "  METHOD: B, D, or F; SPLIT: train or test" >&2
  exit 2
fi

method="$1"
split="$2"
raw="$3"
out="$4"
shared_root="${SHARED_ROOT:-/data/260010257}"
project_root="${PROJECT_ROOT:-$shared_root/3stage_curriculum}"

case "$method" in
  B) method_label='B  全身 PPO' ;;
  D) method_label='D  双策略 IPPO' ;;
  F) method_label='F  双策略 MAPPO' ;;
  *) echo "Unknown method: $method" >&2; exit 2 ;;
esac
case "$split" in
  train) split_label='训练分布代表性回放' ;;
  test) split_label='独立测试集代表性回放' ;;
  *) echo "Unknown split: $split" >&2; exit 2 ;;
esac

for name in bodies.npz traces.npz episodes.csv; do
  test -f "$raw/$name" || { echo "Missing recording: $raw/$name" >&2; exit 3; }
done

urdf="$project_root/OpenHomie/HomieRL/legged_gym/resources/robots/g1_description/g1.urdf"
test -f "$urdf" || { echo "Missing URDF: $urdf" >&2; exit 3; }

renderer="${MESH_RENDERER_PATH:-$project_root/experiments/render_mesh_video.py}"
export PYOPENGL_PLATFORM="${PYOPENGL_PLATFORM:-osmesa}"

test -f "$renderer" || { echo "Missing renderer: $renderer" >&2; exit 3; }
mkdir -p "$out"

extra=()
[[ "${VIDEO_SUCCESS_ONLY:-1}" == 1 ]] && extra+=(--success-only)
[[ -n "${VIDEO_CASE:-}" ]] && extra+=(--case "$VIDEO_CASE")
[[ -n "${VIDEO_MAX_FRAMES:-}" ]] && extra+=(--max-frames "$VIDEO_MAX_FRAMES")

echo "VIDEO_RENDERER=mesh"
echo "VIDEO_GPU_REQUIRED=no"
echo "VIDEO_RAW=$raw"
echo "VIDEO_OUT=$out"
python "$renderer" \
  --bodies "$raw/bodies.npz" \
  --traces "$raw/traces.npz" \
  --episodes "$raw/episodes.csv" \
  --urdf "$urdf" --out "$out" \
  --method-label "$method_label" --split-label "$split_label" \
  --prefix "${method}_${split}" "${extra[@]}"

