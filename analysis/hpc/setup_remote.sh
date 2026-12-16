#!/bin/bash
# Set up a code copy on DelftBlue (run on a login node, which has internet):
# uv, the locked Python environment, the three Borg libraries, then preflight.sh.
#
#   cd /scratch/$USER/code/JUSTICE-<sha> && bash analysis/hpc/setup_remote.sh
#
# Caches and the uv-managed Python live on scratch (home holds 30 GB).
set -eo pipefail   # not -u: /etc/profile may read unset variables
REPO=$(pwd)
MODULES=${MOMA_MODULES-"2026 cpu openmpi"}
BORG_SRC=${BORG_SRC:-/scratch/$USER/borg/src}
STACK=$(echo "$MODULES" | tr ' ' '-')
BORG_BUILD=${BORG_BUILD:-/scratch/$USER/borg/build-$STACK}
export UV_CACHE_DIR=${UV_CACHE_DIR:-/scratch/$USER/.cache/uv}
export UV_PYTHON_INSTALL_DIR=${UV_PYTHON_INSTALL_DIR:-/scratch/$USER/.local/uv-python}
export PATH=$HOME/.local/bin:$PATH

[ -f "$REPO/uv.lock" ] || { echo "run this from a code copy (no uv.lock here)" >&2; exit 1; }
if [ -n "$MODULES" ]; then
    # module comes from the login shell; define it if this shell lacks it
    # shellcheck source=/dev/null
    type module >/dev/null 2>&1 || source /etc/profile >/dev/null 2>&1 || true
    for m in $MODULES; do module load "$m"; done
fi
echo "modules: ${LOADEDMODULES:-none}"

if ! command -v uv >/dev/null; then
    echo "installing uv into ~/.local/bin (from PyPI)"
    python3 -m pip install --user --upgrade uv
fi
uv --version
uv sync --frozen
bash analysis/hpc/build_borg.sh "$BORG_SRC" "$BORG_BUILD" "$REPO"
mkdir -p "/scratch/$USER/logs"
MOMA_MODULES="" bash analysis/hpc/preflight.sh
