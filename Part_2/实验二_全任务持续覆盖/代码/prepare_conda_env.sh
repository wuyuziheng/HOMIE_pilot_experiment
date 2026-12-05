#!/usr/bin/env bash
set -euo pipefail

shared_root="${SHARED_ROOT:-/data/260010257}"
conda_exe="${CONDA_EXE:-$shared_root/miniconda3/bin/conda}"
env_name="${CONDA_ENV_NAME:-homie_curriculum}"
isaac_root="${ISAAC_GYM_ROOT:-$shared_root/isaacgym}"
project_root="${PROJECT_ROOT:-$shared_root/3stage_curriculum}"

test -x "$conda_exe" || { echo "Missing conda: $conda_exe" >&2; exit 2; }
test -d "$isaac_root/python" || { echo "Missing Isaac Gym Preview 4: $isaac_root/python" >&2; exit 2; }
test -f "$project_root/requirements-homie.txt" || { echo "Missing project: $project_root" >&2; exit 2; }
eval "$("$conda_exe" shell.bash hook)"
if ! conda env list | awk '{print $1}' | grep -qx "$env_name"; then
  conda create -y -n "$env_name" -c conda-forge python=3.8 pip gxx_linux-64=11
fi
conda activate "$env_name"
if [[ -z "${CXX:-}" ]] && ! command -v g++ >/dev/null; then
  conda install -y -n "$env_name" -c conda-forge gxx_linux-64=11
  conda activate "$env_name"
fi
compiler="${CXX:-g++}"
command -v "$compiler" >/dev/null || { echo "No C++ compiler after environment activation: $compiler" >&2; exit 2; }

python -m pip install --upgrade 'pip<25'
python -m pip install \
  torch==2.0.1+cu118 torchvision==0.15.2+cu118 torchaudio==2.0.2+cu118 \
  --index-url https://download.pytorch.org/whl/cu118
python -m pip install -r "$project_root/requirements-homie.txt"
# pyrender 0.1.45 declares an obsolete exact PyOpenGL pin.  Install the tested
# headless stack explicitly, then add pyrender without changing those pins.
python -m pip install -r "$project_root/video/requirements-video.txt"
python -m pip install --no-deps pyrender==0.1.45
python -m pip install -e "$isaac_root/python"

ALLOW_NO_CUDA=1 HOMIERL_PREFIX="$CONDA_PREFIX" \
  bash "$project_root/experiments/run.sh" "$project_root/verify_linux.py"
echo "CONDA_ENV_READY=$CONDA_PREFIX"
