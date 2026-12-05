#!/usr/bin/env bash
set -euo pipefail

method="${1:?Usage: run_one_task.sh B|D|F}"
case "$method" in B|D|F) ;; *) echo "Invalid method: $method" >&2; exit 2;; esac

shared_root="${SHARED_ROOT:-/data/260010257}"
project_root="${PROJECT_ROOT:-$shared_root/3stage_curriculum}"
isaac_root="${ISAAC_GYM_ROOT:-$shared_root/isaacgym}"
conda_exe="${CONDA_EXE:-$shared_root/miniconda3/bin/conda}"
env_name="${CONDA_ENV_NAME:-homie_curriculum}"
run_root="${THREE_STAGE_RUN_ROOT:-$project_root/runs/three_stage}"
seed="${SEED:-1621}"
end="${END:-54720}"
threads="${PHYSX_THREADS_PER_RUN:-3}"
walltime="${TASK_WALLTIME:-}"
workspace="${CCI_WORKSPACE:-share-space}"

test -x "$conda_exe" || { echo "Missing conda: $conda_exe" >&2; exit 2; }
test -d "$project_root" || { echo "Missing project: $project_root" >&2; exit 2; }
# Conda-forge compiler activation hooks probe variables such as ADDR2LINE
# before defining them.  Temporarily disable nounset only around activation.
set +u
eval "$("$conda_exe" shell.bash hook)"
conda activate "$env_name"
set -u
# CCI images may inject a system Python (currently 3.12) and its torch library
# into jobs.  This study uses the Python-3.8 Conda torch build; mixing the two
# produces undefined CPython symbols before training starts.  Build a clean,
# explicit runtime path instead of inheriting the container's Python paths.
unset PYTHONPATH PYTHONHOME LD_PRELOAD
torch_lib="$CONDA_PREFIX/lib/python3.8/site-packages/torch/lib"
isaac_bindings="$isaac_root/python/isaacgym/_bindings/linux-x86_64"
test -d "$torch_lib" || { echo "Missing Conda torch libraries: $torch_lib" >&2; exit 2; }
test -d "$isaac_bindings" || { echo "Missing Isaac Gym bindings: $isaac_bindings" >&2; exit 2; }
export LD_LIBRARY_PATH="$torch_lib:$CONDA_PREFIX/lib:$isaac_bindings"
export CC="${SYSTEM_CC:-/usr/bin/gcc}"
export CXX="${SYSTEM_CXX:-/usr/bin/g++}"
export CUDAHOSTCXX="$CXX"
export HOMIERL_PREFIX="$CONDA_PREFIX"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export THREE_STAGE_RUN_ROOT="$run_root"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
cd "$project_root"
mkdir -p "$run_root/seed_${seed}/launcher"
log="$run_root/seed_${seed}/launcher/${method}.cci.log"

stop_cci() {
  if [[ "${STOP_CCI_ON_EXIT:-1}" == 1 ]] && [[ -x /mnt/afs/share/stop-cci ]]; then
    /mnt/afs/share/stop-cci --workspace "$workspace" || true
  fi
}
trap stop_cci EXIT

watchdog_pid=''
if [[ -n "$walltime" ]]; then
  (
    sleep "$walltime"
    echo "CCI task window ${walltime} ended; checkpoints will resume on the next task."
    stop_cci
  ) &
  watchdog_pid="$!"
fi
cancel_watchdog() {
  if [[ -n "$watchdog_pid" ]]; then
    kill "$watchdog_pid" 2>/dev/null || true
  fi
}
trap 'cancel_watchdog; stop_cci' EXIT

cmd=(bash experiments/run.sh experiments/three_stage_worker.py "$method"
     --seed "$seed" --end "$end" --num-threads "$threads"
     --policy-device cuda:0 --run-root "$run_root")

echo "method=$method seed=$seed gpu=$CUDA_VISIBLE_DEVICES run_root=$run_root" | tee -a "$log"
"${cmd[@]}" 2>&1 | tee -a "$log"
