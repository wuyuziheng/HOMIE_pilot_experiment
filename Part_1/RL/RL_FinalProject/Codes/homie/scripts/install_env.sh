#!/usr/bin/env bash
# One-time installation on AFS, including CPU-only CCI preparation.
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/runtime_common.sh"
homie_init
mkdir -p "$HOMIE_RUNTIME" "$HOMIE_ROOT/install-logs" "$HOMIE_ROOT/cache"
command -v flock >/dev/null || { printf 'flock (util-linux) is required\n' >&2; exit 2; }
exec 9>"$HOMIE_RUNTIME/environment.lock"
flock -n -x 9 || { printf 'Environment is being installed or used by a job.\n' >&2; exit 2; }
log_dir=$(mktemp -d "$HOMIE_ROOT/install-logs/install_$(date +%Y%m%d_%H%M%S).XXXXXX")
exec > >(tee "$log_dir/console.log") 2>&1
trap 's=$?; printf "%s\n" "$s" > "$log_dir/exit-code.txt"; trap - EXIT; exit "$s"' EXIT
printf 'Project: %s\nRuntime: %s\nLogs: %s\n' "$HOMIE_ROOT" "$HOMIE_RUNTIME" "$log_dir"
install_step() {
  printf '%s\n' "$1" | tee "$log_dir/current-step.txt" "$HOMIE_RUNTIME/install-step.txt"
}
install_step system-dependencies
cat /etc/os-release
homie_system
if [[ -f "$HOMIE_RUNTIME/READY" ]]; then
  homie_manifest_check
  homie_activate
  python "$HOMIE_SCRIPT_DIR/check_runtime.py" --prefix "$HOMIE_ENV"
  install_step existing-environment-verified
  printf 'Existing environment verified. No Python packages reinstalled.\n'
  exit 0
fi
installer="$HOMIE_ROOT/packages/Miniforge3-Linux-x86_64.sh"
test -f "$installer"
archive=${HOMIE_GYM_ARCHIVE:-}
if [[ -z "$archive" ]]; then
  for name in IsaacGym_Preview_4_Package.tar isaacgym_preview4.tar.gz IsaacGym_Preview_4_Package.tar.gz; do
    if [[ -f "$HOMIE_ROOT/packages/$name" ]]; then archive="$HOMIE_ROOT/packages/$name"; break; fi
  done
fi
[[ -n "$archive" && -f "$archive" ]] || { printf 'Isaac Gym archive missing\n' >&2; exit 2; }
test -f "$HOMIE_CODE_DIR/requirements.txt"
sha256sum "$installer" "$archive" | tee "$log_dir/installers-sha256.txt"
export CONDA_PKGS_DIRS="$HOMIE_ROOT/cache/conda-pkgs"
if [[ ! -x "$HOMIE_CONDA/bin/conda" ]]; then
  [[ ! -e "$HOMIE_CONDA" ]] || {
    printf 'Incomplete Miniforge directory. Keep it for diagnosis and use a new HOMIE_RUNTIME_TAG.\n' >&2; exit 2;
  }
  install_step miniforge-install
  bash "$installer" -b -p "$HOMIE_CONDA"
fi
source "$HOMIE_CONDA/etc/profile.d/conda.sh"
if [[ ! -x "$HOMIE_ENV/bin/python" ]]; then
  [[ ! -e "$HOMIE_ENV" ]] || {
    printf 'Incomplete Python prefix. Keep it for diagnosis and use a new HOMIE_RUNTIME_TAG.\n' >&2; exit 2;
  }
  install_step conda-environment-create
  conda create -y -p "$HOMIE_ENV" --override-channels -c conda-forge python=3.8 pip=24.0
fi
homie_activate
install_step python-build-tools
python -m pip install 'setuptools==65.5.1' 'wheel==0.42.0'
install_step pytorch-install
python -m pip install -c "$HOMIE_SCRIPT_DIR/constraints.txt" torch==2.1.0 torchvision==0.16.0 \
  --index-url https://download.pytorch.org/whl/cu118
install_step isaacgym-extract
if [[ ! -f "$HOMIE_RUNTIME/GYM_EXTRACTED" ]]; then
  mkdir -p "$HOMIE_RUNTIME/gym-source"
  tar --no-same-owner -xf "$archive" -C "$HOMIE_RUNTIME/gym-source"
  test -f "$HOMIE_GYM/setup.py"
  test -f "$HOMIE_GYM/isaacgym/_bindings/linux-x86_64/gym_38.so"
  printf 'complete\n' > "$HOMIE_RUNTIME/GYM_EXTRACTED"
fi
test -f "$HOMIE_GYM/isaacgym/_bindings/linux-x86_64/gym_38.so"
install_step isaacgym-install
python -m pip install -c "$HOMIE_SCRIPT_DIR/constraints.txt" -e "$HOMIE_GYM"
install_step project-dependencies
python -m pip install -c "$HOMIE_SCRIPT_DIR/constraints.txt" -r "$HOMIE_CODE_DIR/requirements.txt"
install_step project-editable-install
python -m pip install -c "$HOMIE_SCRIPT_DIR/constraints.txt" -e "$HOMIE_CODE_DIR/rsl_rl" -e "$HOMIE_CODE_DIR/legged_gym"
install_step dependency-and-import-checks
python -m pip check
python "$HOMIE_SCRIPT_DIR/check_runtime.py" --prefix "$HOMIE_ENV"
python -m pip freeze > "$log_dir/pip-freeze.txt"
conda list --explicit > "$log_dir/conda-explicit.txt"
printf '%s\n' "$HOMIE_ROOT" > "$HOMIE_RUNTIME/project-root.txt"
digest=$(sha256sum "$HOMIE_SCRIPT_DIR/constraints.txt")
printf '%s\n' "${digest%% *}" > "$HOMIE_RUNTIME/constraints.sha256"
printf '%s\n' "$log_dir" > "$HOMIE_RUNTIME/READY"
install_step complete
printf 'INSTALL_READY: %s\nRun GPU verification on ACP: bash scripts/run_acp.sh check\n' "$HOMIE_ENV"
