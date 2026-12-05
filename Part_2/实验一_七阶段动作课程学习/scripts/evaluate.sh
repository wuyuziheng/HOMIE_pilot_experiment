#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/.."
method=${1:?Specify B, D, or F}
case "$method" in B|D|F) ;; *) exit 2 ;; esac
out=${2:-reproduction/$method}
iteration=${3:-010560}
case "$iteration" in 010560|028800|040320) ;; *) exit 2 ;; esac
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
exec experiments/run.sh experiments/gait_eval.py --model "weights/$method/model_${iteration}.pt" \
    --out "$out" --split test --bimanual-study --tray-height --limit-carry-targets \
    --wrist-tray-contact --trial-seed 820117 --seed 1611 --num_envs 288 --record-ids 0 1 2 3 4 240 \
    --headless --task g1 --sim_device cpu --pipeline cpu --num_threads 3
