#!/usr/bin/env bash
set -euo pipefail

# Record comparable held-out trajectories for the beginning and completion of
# stage 3. Rendering is deliberately left to Windows; this job only runs the
# Isaac Gym policy evaluation and writes bodies/traces/episodes.
shared_root="${SHARED_ROOT:-/data/260010257}"
project_root="${PROJECT_ROOT:-$shared_root/3stage_curriculum}"
isaac_root="${ISAAC_GYM_ROOT:-$shared_root/isaacgym}"
run_root="${THREE_STAGE_RUN_ROOT:-$project_root/runs/three_stage}"
seed="${SEED:-1621}"
threads="${PHYSX_THREADS_PER_RUN:-10}"
trial_seed="${STAGE3_VIDEO_TRIAL_SEED:-169091}"
out_root="${STAGE3_RECORDING_ROOT:-$run_root/seed_$seed/stage3_keypoint_recordings}"

set +u
eval "$("$shared_root/miniconda3/bin/conda" shell.bash hook)"
conda activate homie_curriculum
set -u

unset PYTHONPATH PYTHONHOME LD_PRELOAD
export CC="${SYSTEM_CC:-/usr/bin/gcc}"
export CXX="${SYSTEM_CXX:-/usr/bin/g++}"
export CUDAHOSTCXX="$CXX"
export HOMIERL_PREFIX="$CONDA_PREFIX"
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib/python3.8/site-packages/torch/lib:$CONDA_PREFIX/lib:$isaac_root/python/isaacgym/_bindings/linux-x86_64"

cd "$project_root"
mkdir -p "$out_root"

record_one() {
  local method="$1" iteration="$2" label="$3"
  local model="$run_root/seed_$seed/$method/model_$(printf '%06d' "$iteration").pt"
  local raw="$out_root/$method/$iteration/raw"
  test -f "$model" || { echo "Missing checkpoint: $model" >&2; return 2; }
  mkdir -p "$raw"

  if [[ -s "$raw/bodies.npz" && -s "$raw/traces.npz" &&
        -s "$raw/episodes.csv" && -s "$raw/summary.json" ]]; then
    echo "[SKIP] $method $iteration $label already recorded"
    return
  fi

  echo "[RECORD] method=$method iteration=$iteration point=$label seed=$trial_seed"
  bash experiments/run.sh experiments/gait_eval.py \
    --model "$model" --out "$raw" --split test \
    --bimanual-study --tray-height --contact-mode terminate \
    --trial-seed "$trial_seed" --record-ids $(seq 0 287) \
    --seed 1611 --num_envs 288 --headless --task g1 \
    --rl_device cpu --sim_device cpu --pipeline cpu --num_threads "$threads"
  echo "[DONE] method=$method iteration=$iteration point=$label"
}

record_one D 32160 stage3_start
record_one D 34560 stage3_ramp_complete
record_one F 62400 stage3_start
record_one F 64800 stage3_ramp_complete

echo "STAGE3_RECORDINGS_READY=$out_root"
