#!/bin/bash
# Set up a code copy on DelftBlue (run on a login node, which has internet):
# uv, the locked Python environment, the three Borg libraries, then preflight.sh.
#
#   cd /scratch/$USER/code/JUSTICE-<sha> && bash analysis/hpc/setup_remote.sh
#
# Caches and Python live on scratch (home holds 30 GB). Python 3.10 is the build
# uv would install, but downloaded with curl and unpacked with tar: uv streams the
# archive and unpacks it at the same time, and on DelftBlue (2026-12-16) that
# stream stalled past uv's read timeout four times in a row. curl resumes and
# retries, tar has no timeout. MOMA_PYTHON=<python3.10> uses an interpreter you
# already have instead.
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

# python_310: download and unpack the Python 3.10 build uv would choose; prints
# the interpreter. The download list is built into uv, so this needs no network.
python_310() {
    local info version url name stem dest archive tail
    info=$(uv python list "cpython-3.10-linux-x86_64-gnu" --only-downloads --show-urls \
        --output-format json | python3 -c '
import json, sys
rows = [r for r in json.load(sys.stdin) if r["variant"] == "default"]
print(rows[0]["version"], rows[0]["url"])') || return 1
    version=${info%% *}
    url=${info#* }
    name=$(basename "$url" | sed 's/%2B/+/g')
    stem=${name%.tar.gz}
    dest=$PY_HOME/$stem
    if [ -x "$dest/python/bin/python3.10" ]; then
        echo "Python $version already in $dest" >&2
    else
        mkdir -p "$PY_HOME/downloads"
        archive=$PY_HOME/downloads/$name
        tail=${url#*/releases/download/}
        for source in "$url" \
            "https://github.com/astral-sh/python-build-standalone/releases/download/$tail"; do
            echo "downloading Python $version from $source" >&2
            curl -fsSL --retry 5 --retry-delay 10 --connect-timeout 30 -C - \
                -o "$archive" "$source" \
                -w "  %{size_download} bytes in %{time_total} s (%{speed_download} bytes/s)\n" \
                >&2 && break
            echo "  failed (curl exit $?)" >&2
        done
        rm -rf "$dest.tmp" && mkdir -p "$dest.tmp"
        start=$(date +%s)
        if ! tar -xzf "$archive" -C "$dest.tmp"; then
            echo "the archive is damaged; removed, run setup again" >&2
            rm -f "$archive"
            rm -rf "$dest.tmp"
            return 1
        fi
        mv "$dest.tmp" "$dest"
        echo "  unpacked into $dest in $(( $(date +%s) - start )) s" >&2
    fi
    echo "$dest/python/bin/python3.10"
}

PY_HOME=${MOMA_PYTHON_HOME:-/scratch/$USER/.local/python}
PYTHON=${MOMA_PYTHON:-$(python_310)}
"$PYTHON" -c 'import sys; assert sys.version_info[:2] == (3, 10), sys.version'
echo "Python: $PYTHON"

# Packages: a longer read timeout than uv's 30 s, fewer downloads at once, and
# never a Python download by uv.
export UV_PYTHON_DOWNLOADS=never
export UV_HTTP_TIMEOUT=${UV_HTTP_TIMEOUT:-300}
export UV_CONCURRENT_DOWNLOADS=${UV_CONCURRENT_DOWNLOADS:-8}
start=$(date +%s)
uv sync --frozen --python "$PYTHON"
echo "uv sync took $(( $(date +%s) - start )) s"
bash analysis/hpc/build_borg.sh "$BORG_SRC" "$BORG_BUILD" "$REPO"

# The jobs' runtime: Python, packages and code in one file (build_runtime.sh).
stem=$(basename "$(dirname "$(dirname "$(dirname "$PYTHON")")")")
if [ -f "$PY_HOME/downloads/$stem.tar.gz" ]; then
    bash analysis/hpc/build_runtime.sh "$REPO" "$PY_HOME/downloads/$stem.tar.gz"
else
    echo "no Python archive for $PYTHON: no runtime.tar, the jobs read the"
    echo "environment from scratch (slow); unset MOMA_PYTHON to get one"
fi
mkdir -p "/scratch/$USER/logs"
MOMA_MODULES="" bash analysis/hpc/preflight.sh
