#!/usr/bin/env bash
set -euo pipefail

if [[ $# -gt 2 ]]; then
  echo "Usage: $0 [FINAL_TEST_ROOT] [OUTPUT_DIR]" >&2
  exit 2
fi

shared_root="${SHARED_ROOT:-/data/260010257}"
project_root="${PROJECT_ROOT:-$shared_root/3stage_curriculum}"
script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
test_root="${1:-$project_root/runs/three_stage/seed_1621/test}"
out_root="${2:-/tmp/homie_video_cpu_smoke}"
out="$out_root/run_$$"

set +u
eval "$("$shared_root/miniconda3/bin/conda" shell.bash hook)"
conda activate homie_curriculum
set -u

export CUDA_VISIBLE_DEVICES=""
export NVIDIA_VISIBLE_DEVICES="void"
export PYOPENGL_PLATFORM=osmesa
export VIDEO_CASE=straight
export VIDEO_MAX_FRAMES=12
export PROJECT_ROOT="$project_root"

command -v ffmpeg >/dev/null
command -v ffprobe >/dev/null
ldconfig -p | grep 'libOSMesa.so' >/dev/null || {
  echo "Missing libOSMesa; install libosmesa6." >&2
  exit 3
}
ldconfig -p | grep 'libGLU.so' >/dev/null || {
  echo "Missing libGLU; install libglu1-mesa." >&2
  exit 3
}
python - <<'PY'
import os
assert os.environ.get("CUDA_VISIBLE_DEVICES") == ""
assert os.environ.get("PYOPENGL_PLATFORM") == "osmesa"
import pyrender, trimesh, OpenGL
print("OFFSCREEN_BACKEND=osmesa")
print("PYRENDER_VERSION=" + pyrender.__version__)
print("TRIMESH_VERSION=" + trimesh.__version__)
PY

mkdir -p "$out"
for method in B D F; do
  method_root="$test_root/$method"
  iteration="$(find "$method_root" -mindepth 1 -maxdepth 1 -type d -printf '%f\n' | sort -n | tail -n 1)"
  test -n "$iteration" || { echo "No final test recording for $method" >&2; exit 3; }
  raw="$method_root/$iteration"
  method_out="$out/$method"
  # Include failure cases so B also proves the rendering path.
  VIDEO_SUCCESS_ONLY=0 bash "$script_dir/render_recording.sh" \
    "$method" test "$raw" "$method_out"
  video="$(find "$method_out" -maxdepth 1 -type f -name '*.mp4' -print -quit)"
  test -n "$video"
  ffprobe -v error -select_streams v:0 \
    -show_entries stream=codec_name,width,height,nb_frames \
    -of default=noprint_wrappers=1 "$video"
  echo "CPU_SMOKE_VIDEO_${method}=$video"
done
echo "CPU_VIDEO_SMOKE_OK"

