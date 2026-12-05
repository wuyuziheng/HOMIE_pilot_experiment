#!/usr/bin/env bash
set -euo pipefail

# One-command B/D/F video generation for a Linux CPU-only node.
shared_root="${SHARED_ROOT:-/data/260010257}"
script_root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
project_root="${PROJECT_ROOT:-$script_root}"
run_root="${THREE_STAGE_RUN_ROOT:-$project_root/runs/three_stage}"
seed="${SEED:-1621}"

# Runtime scripts never install packages.  System and Conda dependencies must
# be prepared once before this command is started, so an evaluation job cannot
# modify the container or interfere with its SSH service.

set +u
source "$shared_root/miniconda3/etc/profile.d/conda.sh"
conda activate homie_curriculum
set -u

export PROJECT_ROOT="$project_root"
export THREE_STAGE_RUN_ROOT="$run_root"
export CUDA_VISIBLE_DEVICES=""
export NVIDIA_VISIBLE_DEVICES="void"
export SIM_DEVICE=cpu
export SIM_PIPELINE=cpu
export PYOPENGL_PLATFORM=osmesa
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
export PHYSX_THREADS_PER_RUN="${PHYSX_THREADS_PER_RUN:-8}"
export VIDEO_OUTPUT_ROOT="${VIDEO_OUTPUT_ROOT:-$run_root/seed_${seed}/representative_entity_videos}"

for command in python ffmpeg ffprobe; do
  command -v "$command" >/dev/null || {
    echo "Missing command: $command. Prepare the environment once; this script will not install it." >&2
    exit 3
  }
done
ldconfig -p | grep -F 'libOSMesa.so' >/dev/null || {
  echo "Missing libOSMesa. Prepare libosmesa6 once before starting this job." >&2; exit 3;
}
ldconfig -p | grep -F 'libGLU.so' >/dev/null || {
  echo "Missing libGLU. Prepare libglu1-mesa once before starting this job." >&2; exit 3;
}
python - <<'PY'
import os
assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
assert os.environ.get('PYOPENGL_PLATFORM') == 'osmesa'
import pyrender, trimesh, OpenGL
print('OFFSCREEN_RENDERER_READY=osmesa')
PY

cd "$project_root"
mkdir -p "$VIDEO_OUTPUT_ROOT"

echo "Generating B/D/F train and test recordings with CPU PhysX."
echo "B will contain representative FAIL videos because it has no successes."
if [[ "${VIDEO_SMOKE_ONLY:-0}" == 1 ]]; then
  bash video/smoke_test_cpu.sh "$run_root/seed_${seed}/test"
  exit 0
fi
bash cci/export_BDF_success_videos.sh 2>&1 | tee "$VIDEO_OUTPUT_ROOT/generation.log"

count="$(find "$VIDEO_OUTPUT_ROOT" -type f -name '*.mp4' | wc -l)"
echo "VIDEO_COUNT=$count"
echo "VIDEOS_READY=$VIDEO_OUTPUT_ROOT"
test "$count" -ge 30 || {
  echo "Expected at least 30 videos (B/D/F, train/test, six cases); got $count" >&2
  exit 4
}
