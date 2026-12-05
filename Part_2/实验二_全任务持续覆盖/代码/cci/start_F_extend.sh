#!/usr/bin/env bash
set -euo pipefail

# Continue the existing seed-1621 F trajectory.  The worker reconstructs the
# stage-2 streak from decisions/F and passes the newest checkpoint to --resume,
# preserving policies, critics, Adam, exploration noise, command RNG and stage.
shared_root="${SHARED_ROOT:-/data/260010257}"
project_root="${PROJECT_ROOT:-$shared_root/3stage_curriculum}"
run_root="${THREE_STAGE_RUN_ROOT:-$project_root/runs/three_stage}"
seed="${SEED:-1621}"
end="${F_EXTEND_END:-64320}"
out="$run_root/seed_${seed}/F"
decisions="$run_root/seed_${seed}/decisions/F"

latest="$(find "$out" -maxdepth 1 -type f -name 'model_*.pt' -printf '%f\n' \
  | sed -E 's/model_0*([0-9]+)\.pt/\1/' | sort -n | tail -n 1)"
test -n "$latest" || { echo "No F checkpoint found in $out" >&2; exit 2; }
test -f "$out/model_$(printf '%06d' "$latest").pt" || {
  echo "Latest F checkpoint is incomplete: $latest" >&2; exit 2;
}
if (( end <= latest )); then
  echo "F_EXTEND_END=$end must exceed latest checkpoint $latest" >&2
  exit 2
fi

decision_iteration="$(find "$decisions" -maxdepth 1 -type f -name 'after_*.json' -printf '%f\n' \
  | sed -E 's/after_([0-9]+)\.json/\1/' | awk -v latest="$latest" '$1 <= latest' \
  | sort -n | tail -n 1)"
test -n "$decision_iteration" || {
  echo "No curriculum decision at or before checkpoint $latest in $decisions" >&2
  exit 2
}
decision="$decisions/after_${decision_iteration}.json"

echo "F_RESUME_CHECKPOINT=$out/model_$(printf '%06d' "$latest").pt"
echo "F_RESUME_DECISION=$decision"
echo "F_EXTEND_TARGET=$end"
export END="$end"
# Do not stop the CCI workspace or its SSH service when this child script exits.
export STOP_CCI_ON_EXIT="${STOP_CCI_ON_EXIT:-0}"

progress_interval="${F_PROGRESS_INTERVAL:-30}"
progress_log="$run_root/seed_${seed}/launcher/F.extend_progress.log"
mkdir -p "$(dirname "$progress_log")"
progress_reporter() {
  local last_iteration='' line iteration stage stage_progress percent extension_percent checkpoint
  local latest_decision_file streak reason state joint_steps
  while true; do
    if [[ -s "$out/iterations.jsonl" ]]; then
      line="$(tail -n 1 "$out/iterations.jsonl")"
      iteration="$(sed -nE 's/.*"iteration"[[:space:]]*:[[:space:]]*([0-9]+).*/\1/p' <<< "$line")"
      stage="$(sed -nE 's/.*"curriculum_stage"[[:space:]]*:[[:space:]]*([0-9]+).*/\1/p' <<< "$line")"
      stage_progress="$(sed -nE 's/.*"stage_progress"[[:space:]]*:[[:space:]]*([0-9.eE+-]+).*/\1/p' <<< "$line")"
      if [[ -n "$iteration" ]]; then
        state='working'
        [[ "$iteration" != "$last_iteration" ]] && state='advanced'
        percent="$(awk -v now="$iteration" -v target="$end" 'BEGIN {printf "%.2f", 100*now/target}')"
        extension_percent="$(awk -v now="$iteration" -v start="$latest" -v target="$end" \
          'BEGIN {printf "%.2f", 100*(now-start)/(target-start)}')"
        joint_steps=$((iteration * 96 * 32))
        checkpoint="$(find "$out" -maxdepth 1 -type f -name 'model_*.pt' -printf '%f\n' | sort | tail -n 1)"
        latest_decision_file="$(find "$decisions" -maxdepth 1 -type f -name 'after_*.json' -printf '%p\n' | sort -V | tail -n 1)"
        streak='?'; reason='?'
        if [[ -n "$latest_decision_file" ]]; then
          streak="$(sed -nE 's/.*"next_streak"[[:space:]]*:[[:space:]]*([0-9]+).*/\1/p' "$latest_decision_file")"
          reason="$(sed -nE 's/.*"reason"[[:space:]]*:[[:space:]]*"([^"]+)".*/\1/p' "$latest_decision_file")"
        fi
        printf '[F_PROGRESS] time=%s state=%s iteration=%s/%s total=%s%% extension=%s%% joint_steps=%s stage=%s stage_progress=%s streak=%s decision=%s checkpoint=%s\n' \
          "$(date '+%F %T')" "$state" "$iteration" "$end" "$percent" \
          "$extension_percent" "$joint_steps" "${stage:-?}" "${stage_progress:-?}" \
          "$streak" "$reason" "${checkpoint:-none}" | tee -a "$progress_log"
        last_iteration="$iteration"
      fi
    else
      printf '[F_PROGRESS] time=%s waiting_for_iterations_log=%s\n' \
        "$(date '+%F %T')" "$out/iterations.jsonl" | tee -a "$progress_log"
    fi
    sleep "$progress_interval"
  done
}

progress_reporter &
reporter_pid=$!
cleanup_reporter() {
  kill "$reporter_pid" 2>/dev/null || true
  wait "$reporter_pid" 2>/dev/null || true
}
trap cleanup_reporter EXIT INT TERM

set +e
bash "$project_root/cci/run_one_task.sh" F
status=$?
set -e
cleanup_reporter
trap - EXIT INT TERM
exit "$status"
