#!/usr/bin/env bash
# Course project, ACP GPU job. The runtime and G1 assets are already on AFS.
set -euo pipefail
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
source "$here/../scripts/runtime_common.sh"
homie_init
stage=${1:-smoke}
choice=${2:-all}
seed=${3:-1}
unset ACL_CHECKPOINT
export ACL_UPPER_FORCE=${ACL_UPPER_FORCE:-1}
[[ "$ACL_UPPER_FORCE" == 1 || "$ACL_UPPER_FORCE" == 0 ]] || { echo 'ACL_UPPER_FORCE must be 0 or 1'; exit 2; }
case "$stage" in
  smoke) n=64;  ACL_ITERATIONS=6;   ACL_INTERVAL=3;  ACL_REPS=8;  ACL_SECONDS=2 ;;
  pilot) n=256; ACL_ITERATIONS=100; ACL_INTERVAL=25; ACL_REPS=32; ACL_SECONDS=20 ;;
  full) n=4096; ACL_ITERATIONS=2000; ACL_INTERVAL=25; ACL_REPS=32; ACL_SECONDS=20 ;;
  monitor)
    [[ -f "$choice" ]] || { echo 'Pass the path of an existing G1 checkpoint'; exit 2; }
    export ACL_CHECKPOINT
    ACL_CHECKPOINT=$(realpath -- "$choice")
    choice=homie
    ACL_REPS=32; ACL_SECONDS=20; ACL_ITERATIONS=0; ACL_INTERVAL=1
    ;;
  *) echo 'Choose smoke, pilot, full or monitor'; exit 2 ;;
esac
case "$choice" in
  all) methods=(uniform5 joint_lp joint_alp joint_f) ;;
  with_fixed) methods=(uniform5 joint_fixed joint_lp joint_alp joint_f) ;;
  uniform5|joint_fixed|joint_lp|joint_alp|joint_f) methods=("$choice") ;;
  homie) [[ "$stage" == monitor ]] || exit 2; methods=(homie) ;;
  *) echo 'Choose all, with_fixed, uniform5, joint_fixed, joint_lp, joint_alp or joint_f'; exit 2 ;;
esac
[[ "$seed" =~ ^[0-9]{1,8}$ ]] || { echo 'Seed must contain 1 to 8 decimal digits'; exit 2; }
export ACL_INTERVAL ACL_ITERATIONS ACL_REPS ACL_SECONDS ACL_OUT ACL_METHOD ACL_ROLE=train
export ACL_STAGE="$stage"
exec 9>"$HOMIE_RUNTIME/environment.lock"
flock -n -s 9 || { echo 'AFS environment is being updated'; exit 2; }
homie_manifest_check
mkdir -p "$HOMIE_ROOT/runs"
suite=$(mktemp -d "$HOMIE_ROOT/runs/acl_v2_${stage}_s${seed}.XXXXXX")
exec > >(tee "$suite/console.log") 2>&1
trap 'rc=$?; echo "$rc" > "$suite/exit-code.txt"' EXIT
echo "ACL_OUTPUT $suite"
homie_system
homie_activate
export MPLBACKEND=Agg
export MPLCONFIGDIR
MPLCONFIGDIR=$(mktemp -d "${TMPDIR:-/tmp}/acl-mpl.XXXXXX")
cd "$HOMIE_CODE_DIR"
if [[ "$stage" == monitor ]]; then
  ACL_ROLE=motion; ACL_OUT=$suite; ACL_METHOD=checkpoint
  # The filename alone does not establish completed updates for a resumed run.
  export ACL_ITERATION=-1 ACL_RESULT="$suite/motion_checkpoint.json"
  python -u "$here/experiment.py" --task g1 --headless --seed "$((10#$seed + 30000))" \
    --num_envs "$((5 * ACL_REPS))" --rl_device cuda:0 --sim_device cuda:0
  python "$here/check_results.py" motion "$suite/motion_checkpoint"
  echo "ACL_CHECKPOINT_PASS $suite"
  exit 0
fi
for ACL_METHOD in "${methods[@]}"; do
  ACL_OUT="$suite/$ACL_METHOD"
  mkdir "$ACL_OUT"
  echo "ACL_START method=$ACL_METHOD train_envs=$n iterations=$ACL_ITERATIONS"
  run_args=(--run_name "$ACL_METHOD")
  if [[ "$stage" == full ]]; then
    run_args=(--experiment_name homie_g1_baseline --run_name "train_s$((10#$seed))")
  fi
  python -u "$here/experiment.py" --task g1 --headless --seed "$seed" --num_envs "$n" \
    --rl_device cuda:0 --sim_device cuda:0 --max_iterations "$ACL_ITERATIONS" "${run_args[@]}"
  if [[ "$stage" == full ]]; then
    checkpoints=("$ACL_OUT"/training/*/model_1999.pt)
    [[ ${#checkpoints[@]} == 1 && -f "${checkpoints[0]}" ]]
    mkdir "$ACL_OUT/old_protocol"
    HOMIE_RECORD_DIR="$ACL_OUT/old_protocol" HOMIE_RECORD_CHECKPOINT="${checkpoints[0]}" \
      python -u "$here/evaluate_g1_reference.py" --task g1 --headless --seed 42 --num_envs 1000 \
        --rl_device cuda:0 --sim_device cuda:0
  fi
done
python "$here/check_results.py" "$suite" "$ACL_ITERATIONS" "$ACL_INTERVAL" "${methods[@]}"
echo "ACL_SUITE_PASS $suite"
