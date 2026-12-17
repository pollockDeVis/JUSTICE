#!/bin/bash
# Pack the runtime of a code copy into one file, <code copy>/runtime.tar: Python
# 3.10 with every locked package (no dev group) in its own site-packages, and the
# code (without .venv, tests, docs and notebooks), bytecode compiled. The jobs
# unpack it onto the node's local disk (analysis/hpc/runtime.sh) and run from
# there, because reading the 1.2 GB, 32,000-file environment from /scratch costs
# minutes per Python process on DelftBlue (measured 2026-12-16: about 4.5 minutes
# per stage; BeeGFS keeps no file cache on the compute nodes).
#
#   bash analysis/hpc/build_runtime.sh <code copy> <python archive (.tar.gz)>
#
# Built in local /tmp of the login node, then written to scratch as one file.
set -eo pipefail
export PYTHONNOUSERSITE=1   # only the packages installed here
CODE=$(cd "${1:?usage: build_runtime.sh <code copy> <python archive>}" && pwd)
ARCHIVE=${2:?usage: build_runtime.sh <code copy> <python archive>}
[ -f "$CODE/uv.lock" ] || { echo "no uv.lock in $CODE" >&2; exit 1; }
[ -f "$ARCHIVE" ] || { echo "no Python archive $ARCHIVE" >&2; exit 1; }

BUILD=$(mktemp -d "${TMPDIR:-/tmp}/moma_runtime_XXXXXX")
trap 'rm -rf "$BUILD"' EXIT
start=$(date +%s)
echo "building the runtime in $BUILD"

tar -xzf "$ARCHIVE" -C "$BUILD"                           # -> $BUILD/python
PY=$BUILD/python/bin/python3.10
(cd "$CODE" && uv export --frozen --no-dev --no-emit-project --quiet) > "$BUILD/requirements.txt"
UV_CACHE_DIR=$BUILD/uv-cache uv pip install --quiet --python "$PY" \
    --break-system-packages --compile-bytecode -r "$BUILD/requirements.txt"
rm -rf "$BUILD/uv-cache"

mkdir -p "$BUILD/code"
tar -C "$CODE" -cf - --exclude=./.venv --exclude=./tests --exclude=./docs \
    --exclude='*.ipynb' --exclude=./runtime.tar --exclude='__pycache__' . \
    | tar -C "$BUILD/code" -xf -
"$PY" -m compileall -q "$BUILD/code" >/dev/null
(cd "$BUILD/code" && "$PY" -c "import justice, analysis.moma_pipeline.cli, run_optimization")

tar -cf "$CODE/runtime.tar.tmp" -C "$BUILD" python code
mv "$CODE/runtime.tar.tmp" "$CODE/runtime.tar"
echo "runtime.tar: $(du -h "$CODE/runtime.tar" | cut -f1), $(tar -tf "$CODE/runtime.tar" | wc -l) files, built in $(( $(date +%s) - start )) s"
