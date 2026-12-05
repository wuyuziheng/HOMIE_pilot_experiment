#!/usr/bin/env bash
set -euo pipefail

shared_root="${SHARED_ROOT:-/data/260010257}"
project_root="${PROJECT_ROOT:-$shared_root/3stage_curriculum}"
isaac_root="${ISAAC_GYM_ROOT:-$shared_root/isaacgym}"
run_root="${THREE_STAGE_RUN_ROOT:-$project_root/runs/three_stage}"
seed="${SEED:-1621}"
threads="${PHYSX_THREADS_PER_RUN:-3}"
# The two-palm tray articulation loop is intentionally CPU-PhysX-only.
# A CUDA simulator is rejected by bimanual_gait.py even when a GPU is present.
sim_device="${SIM_DEVICE:-cpu}"
pipeline="${SIM_PIPELINE:-cpu}"
output_root="${VIDEO_OUTPUT_ROOT:-$run_root/seed_${seed}/representative_success_videos}"

set +u
eval "$("$shared_root/miniconda3/bin/conda" shell.bash hook)"
conda activate homie_curriculum
set -u

export CC=/usr/bin/gcc
export CXX=/usr/bin/g++
export CUDAHOSTCXX=/usr/bin/g++
export HOMIERL_PREFIX="$CONDA_PREFIX"
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
unset PYTHONPATH PYTHONHOME LD_PRELOAD
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib/python3.8/site-packages/torch/lib:$CONDA_PREFIX/lib:$isaac_root/python/isaacgym/_bindings/linux-x86_64"

cd "$project_root"
mkdir -p "$output_root"

select_checkpoint() {
  python - "$run_root/seed_${seed}/decisions/$1" <<'PY'
import json, sys
from pathlib import Path

ranked=[]
for path in Path(sys.argv[1]).glob('after_*.json'):
    data=json.loads(path.read_text())
    strict=list(data.get('strict_success',{}).values())
    action=list(data.get('action_success',{}).values())
    if not action:
        continue
    iteration=int(path.stem.split('_')[-1])
    # Prefer a checkpoint covering every maneuver under the strict evaluator,
    # then total strict coverage, then diagnostic action coverage.
    ranked.append((min(strict or [0]),sum(strict),min(action),sum(action),iteration,
                   data['trial_seed']))
if not ranked:
    raise SystemExit(f'No curriculum decisions found in {sys.argv[1]}')
*_,iteration,trial_seed=max(ranked)
print(iteration,trial_seed)
PY
}

evaluate_and_render() {
  local method="$1" iteration="$2" split="$3" trial_seed="$4"
  local count split_arg
  if [[ "$split" == train ]]; then
    count=96
    split_arg=dev
  else
    count=288
    split_arg=test
  fi

  local model="$run_root/seed_${seed}/$method/model_$(printf '%06d' "$iteration").pt"
  local dest="$output_root/$method/$split/model_${iteration}"
  local raw="$dest/raw"
  test -f "$model" || { echo "Missing checkpoint: $model" >&2; return 2; }
  mkdir -p "$raw"

  echo "[$method/$split] evaluating $model with seed $trial_seed"
  bash experiments/run.sh experiments/gait_eval.py \
    --model "$model" --out "$raw" --split "$split_arg" \
    --bimanual-study --tray-height --contact-mode terminate \
    --trial-seed "$trial_seed" --record-ids $(seq 0 $((count-1))) \
    --seed 1611 --num_envs "$count" --headless --task g1 \
    --sim_device "$sim_device" --pipeline "$pipeline" --num_threads "$threads"

  local success_only=1
  # B has no successful episodes.  Keep six representative FAIL videos so the
  # baseline remains visible instead of silently producing an empty folder.
  [[ "$method" == B ]] && success_only=0
  VIDEO_SUCCESS_ONLY="$success_only" bash video/render_recording.sh \
    "$method" "$split" "$raw" "$dest"
}

for method in B D F; do
  read -r iteration train_seed <<< "$(select_checkpoint "$method")"
  printf '{"method":"%s","iteration":%s,"train_seed":%s,"test_seed":169091}\n' \
    "$method" "$iteration" "$train_seed" > "$output_root/$method-selection.json"
  evaluate_and_render "$method" "$iteration" train "$train_seed"
  evaluate_and_render "$method" "$iteration" test 169091
done

python - "$output_root" <<'PY'
import csv, json, sys
from pathlib import Path

root=Path(sys.argv[1])
report=[]
for selection in sorted(root.glob('*-selection.json')):
    meta=json.loads(selection.read_text())
    for split in ('train','test'):
        folder=root/meta['method']/split/f"model_{meta['iteration']}"
        rows=list(csv.DictReader((folder/'raw'/'episodes.csv').open()))
        success=sum(str(row.get('success','')).lower() in ('true','1') for row in rows)
        videos=json.loads((folder/'manifest.json').read_text())
        missing=json.loads((folder/'missing_success_cases.json').read_text())
        report.append({**meta,'split':split,'success':success,'episodes':len(rows),
                       'success_rate':success/max(len(rows),1),'videos':len(videos),
                       'missing_success_cases':missing,'folder':str(folder)})
(root/'report.json').write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n')
for row in report:
    print(f"{row['method']} {row['split']}: {row['success']}/{row['episodes']} "
          f"success, {row['videos']} videos, missing={row['missing_success_cases']}")
print(f"REPORT={root/'report.json'}")
PY

echo "VIDEOS_READY=$output_root"
