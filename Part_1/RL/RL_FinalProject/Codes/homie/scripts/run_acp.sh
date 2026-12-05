#!/usr/bin/env bash
# Load the AFS environment; do not rebuild Python dependencies.
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/runtime_common.sh"
homie_init
stage=${1:-check}
case "$stage" in
  check|smoke) num_envs=${2:-64}; iterations=${3:-10} ;;
  train) num_envs=${2:-4096}; iterations=${3:-2000} ;;
  record) num_envs=${2:-1}; iterations=${3:-1} ;;
  *) printf 'Usage: bash scripts/run_acp.sh check|smoke|train|record [envs] [additional_iterations] [seed]\n' >&2; exit 2 ;;
esac
seed=${4:-1}
for value in "$num_envs" "$iterations"; do
  [[ "$value" =~ ^[1-9][0-9]*$ ]] || { printf 'Positive integers required\n' >&2; exit 2; }
done
[[ "$seed" =~ ^[0-9]+$ ]] || { printf 'Nonnegative seed required\n' >&2; exit 2; }
[[ -d "$HOMIE_RUNTIME" ]] || { printf 'Run bash scripts/install_env.sh first.\n' >&2; exit 2; }
command -v flock >/dev/null
exec 9>"$HOMIE_RUNTIME/environment.lock"
flock -n -s 9 || { printf 'Environment installation/update is in progress.\n' >&2; exit 2; }
homie_manifest_check
mkdir -p "$HOMIE_ROOT/runs"
export HOMIE_RECORD_DIR
HOMIE_RECORD_DIR=$(mktemp -d "$HOMIE_ROOT/runs/${stage}_s${seed}_$(date +%Y%m%d_%H%M%S).XXXXXX")
exec > >(tee "$HOMIE_RECORD_DIR/console.log") 2>&1
trap 's=$?; printf "%s\n" "$s" > "$HOMIE_RECORD_DIR/exit-code.txt"; trap - EXIT; exit "$s"' EXIT
printf 'Project: %s\nRuntime: %s\nRecords: %s\n' "$HOMIE_ROOT" "$HOMIE_RUNTIME" "$HOMIE_RECORD_DIR"
homie_system
homie_activate
nvidia-smi | tee "$HOMIE_RECORD_DIR/nvidia-smi.txt"
cp "$HOMIE_SCRIPT_DIR/constraints.txt" "$HOMIE_RECORD_DIR/"
printf 'stage=%s\nenvs=%s\nadditional_iterations=%s\nseed=%s\nruntime=%s\nresume=%s\n' \
  "$stage" "$num_envs" "$iterations" "$seed" "$HOMIE_RUNTIME" "${HOMIE_RESUME_PATH:-}" > "$HOMIE_RECORD_DIR/launch.txt"
python "$HOMIE_SCRIPT_DIR/check_runtime.py" --prefix "$HOMIE_ENV"
python "$HOMIE_SCRIPT_DIR/check_physics.py"
[[ "$stage" != check ]] || exit 0
python -m pip freeze > "$HOMIE_RECORD_DIR/pip-freeze.txt"
if [[ "$stage" == record ]]; then
  cd "$HOMIE_CODE_DIR"
  python -u "$HOMIE_SCRIPT_DIR/record_acp.py" \
    --task g1 --headless --num_envs "$num_envs" --seed "$seed" \
    --rl_device cuda:0 --sim_device cuda:0
  exit 0
fi
resume_args=()
if [[ -n "${HOMIE_RESUME_PATH:-}" ]]; then
  test -f "$HOMIE_RESUME_PATH"
  resume_args+=(--resume)
fi
cd "$HOMIE_CODE_DIR"
python -u "$HOMIE_SCRIPT_DIR/train_acp.py" \
  --task g1 --headless --num_envs "$num_envs" \
  --experiment_name homie_g1_baseline --run_name "${stage}_s${seed}" \
  --seed "$seed" --max_iterations "$iterations" \
  --rl_device cuda:0 --sim_device cuda:0 "${resume_args[@]}"
