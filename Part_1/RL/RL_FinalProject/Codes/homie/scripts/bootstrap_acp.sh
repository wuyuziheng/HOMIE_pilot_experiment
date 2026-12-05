#!/usr/bin/env bash
# Compatibility redirect: old commands no longer reinstall dependencies.
set -euo pipefail
old_root=${1:?Use: bash scripts/install_env.sh, then bash scripts/run_acp.sh smoke}
shift
script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
actual_root=$(cd -- "$script_dir/.." && pwd)
requested_root=$(cd -- "$old_root" && pwd)
[[ "$requested_root" == "$actual_root" ]] || { printf 'Project root does not match script location\n' >&2; exit 2; }
printf 'Legacy command: forwarding to run_acp.sh without reinstalling.\n'
exec bash "$script_dir/run_acp.sh" "$@"
