#!/usr/bin/env bash
set -euo pipefail

# Record a common training-distribution and held-out-test replay for every
# curriculum comparison checkpoint. Existing recordings with the exact test
# seed are copied into the standardized tree; only missing data are simulated.
shared_root="${SHARED_ROOT:-/data/260010257}"
project_root="${PROJECT_ROOT:-$shared_root/3stage_curriculum}"
isaac_root="${ISAAC_GYM_ROOT:-$shared_root/isaacgym}"
run_root="${THREE_STAGE_RUN_ROOT:-$project_root/runs/three_stage}"
seed="${SEED:-1621}"
threads="${PHYSX_THREADS_PER_RUN:-10}"
train_seed="${VIDEO_TRAIN_SEED:-528031}"
test_seed="${VIDEO_TEST_SEED:-169091}"
out_root="${VIDEO_COMPARISON_RECORDING_ROOT:-$run_root/seed_$seed/video_comparison_recordings}"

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

complete_recording() {
  local raw="$1"
  [[ -s "$raw/bodies.npz" && -s "$raw/traces.npz" &&
     -s "$raw/episodes.csv" && -s "$raw/summary.json" ]] || return 1
  # A legacy "representative" recording may contain a complete metric CSV but
  # body trajectories for successful action families only.  Such a directory
  # cannot produce the required six-way comparison, so do not reuse/skip it.
  python - "$raw" <<'PY'
import csv
import sys
from pathlib import Path

import numpy as np

raw = Path(sys.argv[1])
required = {
    "straight", "reverse_turn", "stop_restart",
    "turn_stop_restart", "pivot_stop_restart", "gentle_turn",
}
rows = list(csv.DictReader((raw / "episodes.csv").open()))
ids = [int(value) for value in np.load(raw / "bodies.npz", allow_pickle=True)["ids"]]
covered = {rows[env_id]["case"] for env_id in ids if 0 <= env_id < len(rows)}
raise SystemExit(0 if required <= covered else 1)
PY
}

reuse_recording() {
  local source="$1" dest="$2"
  if complete_recording "$dest"; then
    return
  fi
  if complete_recording "$source" && grep -q "\"seed\"[[:space:]]*:[[:space:]]*$test_seed" "$source/summary.json"; then
    mkdir -p "$dest"
    cp "$source/bodies.npz" "$source/traces.npz" "$source/episodes.csv" "$source/summary.json" "$dest/"
    echo "[REUSE] $source -> $dest"
  fi
}

# Reuse the fixed-seed held-out trajectories already produced in prior work.
reuse_recording "$run_root/seed_$seed/stage3_keypoint_recordings/D/32160/raw" "$out_root/D/32160/test/raw"
reuse_recording "$run_root/seed_$seed/stage3_keypoint_recordings/D/34560/raw" "$out_root/D/34560/test/raw"
reuse_recording "$run_root/seed_$seed/stage3_keypoint_recordings/F/62400/raw" "$out_root/F/62400/test/raw"
reuse_recording "$run_root/seed_$seed/stage3_keypoint_recordings/F/64800/raw" "$out_root/F/64800/test/raw"
reuse_recording "$run_root/seed_$seed/test/D/54720" "$out_root/D/54720/test/raw"
reuse_recording "$run_root/seed_$seed/test/F/54720" "$out_root/F/54720/test/raw"

record_one() {
  local method="$1" iteration="$2" split="$3"
  local model="$run_root/seed_$seed/$method/model_$(printf '%06d' "$iteration").pt"
  local raw="$out_root/$method/$iteration/$split/raw"
  local eval_split count trial
  test -f "$model" || { echo "Missing checkpoint: $model" >&2; return 2; }

  if complete_recording "$raw"; then
    echo "[SKIP] method=$method iteration=$iteration split=$split"
    return
  fi

  if [[ "$split" == train ]]; then
    eval_split=dev
    count=96
    trial="$train_seed"
  else
    eval_split=test
    count=288
    trial="$test_seed"
  fi
  mkdir -p "$raw"
  echo "[RECORD] method=$method iteration=$iteration split=$split envs=$count seed=$trial"
  bash experiments/run.sh experiments/gait_eval.py \
    --model "$model" --out "$raw" --split "$eval_split" \
    --bimanual-study --tray-height --contact-mode terminate \
    --trial-seed "$trial" --record-ids $(seq 0 $((count-1))) \
    --seed 1611 --num_envs "$count" --headless --task g1 \
    --rl_device cpu --sim_device cpu --pipeline cpu --num_threads "$threads"
  echo "[DONE] method=$method iteration=$iteration split=$split"
}

for spec in D:29040 D:32160 D:34560 D:54720 F:51360 F:62400 F:64800 F:54720; do
  method="${spec%%:*}"
  iteration="${spec##*:}"
  record_one "$method" "$iteration" train
  record_one "$method" "$iteration" test
done

echo "VIDEO_COMPARISON_RECORDINGS_READY=$out_root"
