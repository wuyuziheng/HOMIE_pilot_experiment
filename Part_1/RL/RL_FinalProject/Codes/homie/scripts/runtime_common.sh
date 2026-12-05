#!/usr/bin/env bash
# Shared functions for persistent AFS installation and ACP execution.
set -euo pipefail

homie_init() {
  # Clean before spawning even path-discovery subprocesses.
  unset PYTHONPATH PYTHONHOME LD_PRELOAD LD_AUDIT
  export LD_LIBRARY_PATH="${HOMIE_DRIVER_LIBRARY_PATH:-/usr/local/nvidia/lib:/usr/local/nvidia/lib64:/usr/lib/x86_64-linux-gnu:/lib/x86_64-linux-gnu}"
  HOMIE_SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
  HOMIE_ROOT=$(cd -- "$HOMIE_SCRIPT_DIR/.." && pwd)
  [[ "$(uname -s)" == Linux && "$(uname -m)" == x86_64 ]] || {
    printf 'Run on Linux x86_64 CCI/ACP, not Windows.\n' >&2; exit 2;
  }
  local tag=${HOMIE_RUNTIME_TAG:-py38-cu118-v1}
  [[ "$tag" =~ ^[A-Za-z0-9_-]+$ ]] || { printf 'Invalid runtime tag\n' >&2; exit 2; }
  HOMIE_RUNTIME="$HOMIE_ROOT/runtime/$tag"
  HOMIE_CONDA="$HOMIE_RUNTIME/miniforge"
  HOMIE_ENV="$HOMIE_RUNTIME/env"
  HOMIE_GYM="$HOMIE_RUNTIME/gym-source/isaacgym/python"
  export HOMIE_CODE_DIR="$HOMIE_ROOT/code/OpenHomie-main/HomieRL"
  export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
}

homie_system() {
  local missing=0 tool lib available
  for tool in gcc g++ make git; do
    if ! command -v "$tool" >/dev/null; then printf 'Missing tool: %s\n' "$tool"; missing=1; fi
  done
  available=$(ldconfig -p 2>/dev/null || true)
  for lib in libX11.so.6 libGL.so.1 libXext.so.6 libXrender.so.1 libSM.so.6 libgthread-2.0.so.0; do
    if ! grep -F "$lib" <<< "$available" >/dev/null; then printf 'Missing system library: %s\n' "$lib"; missing=1; fi
  done
  [[ "$missing" == 1 || "${HOMIE_INSTALL_SYSTEM:-auto}" == 1 ]] || return 0
  if [[ "${HOMIE_INSTALL_SYSTEM:-auto}" == 0 || "$(id -u)" != 0 ]] || ! command -v apt-get >/dev/null; then
    printf 'System dependencies missing. Ask for a compatible image or root/apt support.\n' >&2
    printf 'Ubuntu packages: build-essential git libx11-6 libgl1 libglib2.0-0 libxext6 libxrender1 libsm6\n' >&2
    exit 2
  fi
  apt-get update
  DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
    build-essential ca-certificates git libx11-6 libgl1 libglib2.0-0 libxext6 libxrender1 libsm6
}

homie_activate() {
  [[ -f "$HOMIE_CONDA/etc/profile.d/conda.sh" ]] || { printf 'Install first: bash scripts/install_env.sh\n' >&2; exit 2; }
  source "$HOMIE_CONDA/etc/profile.d/conda.sh"
  conda activate "$HOMIE_ENV"
  # Activation alone does not isolate the ELF loader from the base image.
  unset PYTHONPATH PYTHONHOME LD_PRELOAD LD_AUDIT
  export LD_LIBRARY_PATH="$HOMIE_ENV/lib/python3.8/site-packages/torch/lib:$HOMIE_ENV/lib:${HOMIE_DRIVER_LIBRARY_PATH:-/usr/local/nvidia/lib:/usr/local/nvidia/lib64:/usr/lib/x86_64-linux-gnu:/lib/x86_64-linux-gnu}"
  homie_pip_cache
  export CONDA_PKGS_DIRS="$HOMIE_ROOT/cache/conda-pkgs"
  export MAX_JOBS=${MAX_JOBS:-2}
  export TORCH_EXTENSIONS_DIR="${TMPDIR:-/tmp}/homie-extensions-$(id -u)-${HOMIE_RUNTIME##*/}"
}

homie_pip_cache() {
  local candidate probe
  candidate=${HOMIE_PIP_CACHE_DIR:-"$HOMIE_ROOT/cache/pip"}
  # AFS identity mapping may make a writable directory foreign-owned to root.
  if mkdir -p "$candidate" 2>/dev/null && [[ -O "$candidate" && -w "$candidate" ]]; then
    if probe=$(mktemp "$candidate/.write-test.XXXXXX" 2>/dev/null); then
      rm -f -- "$probe"
      export PIP_CACHE_DIR="$candidate"
      printf 'Pip cache: %s (persistent only if this path is on AFS)\n' "$PIP_CACHE_DIR"
      return 0
    fi
  fi
  printf 'AFS pip cache is unavailable or foreign-owned to uid %s: %s\n' "$(id -u)" "$candidate" >&2
  ls -ld -- "$candidate" "$(dirname -- "$candidate")" 2>/dev/null || true
  if [[ "${HOMIE_REQUIRE_PERSISTENT_CACHE:-0}" == 1 ]]; then
    printf 'Fix AFS UID/permissions or set HOMIE_PIP_CACHE_DIR to an owned, writable AFS directory.\n' >&2
    exit 2
  fi
  export PIP_CACHE_DIR
  PIP_CACHE_DIR=$(mktemp -d "${TMPDIR:-/tmp}/homie-pip-$(id -u).XXXXXX")
  printf 'Using local pip cache: %s; it will NOT survive container replacement.\n' "$PIP_CACHE_DIR" >&2
}

homie_manifest_check() {
  local saved current
  [[ -f "$HOMIE_RUNTIME/READY" ]] || { printf 'Environment incomplete. Run bash scripts/install_env.sh first.\n' >&2; exit 2; }
  [[ "$(cat "$HOMIE_RUNTIME/project-root.txt")" == "$HOMIE_ROOT" ]] || {
    printf 'AFS absolute path changed. Use the same path in CCI/ACP, or install a new runtime tag.\n' >&2; exit 2;
  }
  saved=$(cat "$HOMIE_RUNTIME/constraints.sha256")
  current=$(sha256sum "$HOMIE_SCRIPT_DIR/constraints.txt")
  current=${current%% *}
  [[ "$saved" == "$current" ]] || {
    printf 'Constraints changed. Install a new HOMIE_RUNTIME_TAG.\n' >&2; exit 2;
  }
}
