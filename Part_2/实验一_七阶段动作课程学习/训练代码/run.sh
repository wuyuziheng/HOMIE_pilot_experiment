#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/.."
prefix="${HOMIERL_PREFIX:-/afs/L202500118/wangjt/software/miniconda3/envs/homierl}"
libs="$PWD/OpenHomie/HomieRL"
export PYTHONPATH="$libs/legged_gym:$libs/rsl_rl${PYTHONPATH:+:$PYTHONPATH}"
export PATH="$prefix/bin:$PATH"
export LD_LIBRARY_PATH="$prefix/lib:${LD_LIBRARY_PATH:-}"
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1}
exec "$prefix/bin/python" "$@"
