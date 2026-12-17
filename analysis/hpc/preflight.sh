#!/bin/bash
# Checks on a login node, before anything goes into the queue (no job needed):
# modules, Python environment, Borg libraries, the serial Borg direction test, the
# game files, a 3-policy prepilot of g0, and sbatch --test-only on every job script
# (which catches a wrong account, partition or memory line without queueing).
#
#   cd <code copy> && bash analysis/hpc/preflight.sh
#
# Prints PASS or FAIL per check and exits with the number of failed checks.
REPO=$(pwd)
PY=${MOMA_PY:-$REPO/.venv/bin/python}
MODULES=${MOMA_MODULES-"2026 cpu openmpi"}
ACCOUNT=${MOMA_ACCOUNT:-research-tpm-mas}
RUNS=${MOMA_RUNS:-/scratch/$USER/moma_runs}
failed=0

check() {  # check <name> <command...>
    local name=$1; shift
    local out
    if out=$("$@" 2>&1); then
        echo "PASS  $name"
    else
        echo "FAIL  $name"
        echo "$out" | tail -n 15 | sed 's/^/      /'
        failed=$((failed + 1))
    fi
}

if [ -n "$MODULES" ]; then
    # module comes from the login shell; define it if this shell lacks it
    # shellcheck source=/dev/null
    type module >/dev/null 2>&1 || source /etc/profile >/dev/null 2>&1 || true
    for m in $MODULES; do module load "$m" || failed=$((failed + 1)); done
fi
echo "code copy $REPO, commit $(cat "$REPO/COMMIT" 2>/dev/null || echo unknown)"
echo "modules: ${LOADEDMODULES:-none}"

check "python 3.10 in .venv" "$PY" -c "import sys; assert sys.version_info[:2] == (3, 10), sys.version"
check "imports" "$PY" -c "import justice, ema_workbench, platypus, analysis.moma_pipeline"
check "libmpi.so loads" "$PY" -c "from ctypes import CDLL, RTLD_GLOBAL; CDLL('libmpi.so', RTLD_GLOBAL)"
for lib in libborg.so libborgms.so libborgmm.so; do
    check "solvers/moea/$lib" test -f "$REPO/solvers/moea/$lib"
done
check "libborgmm.so exports ms_max_time and output_frequency" bash -c \
    "nm -D '$REPO/solvers/moea/libborgmm.so' | grep -q ' T BORG_Algorithm_ms_max_time\$' &&
     nm -D '$REPO/solvers/moea/libborgmm.so' | grep -q ' T BORG_Algorithm_output_frequency\$'"
check "serial Borg maximizes what is declared maximized" \
    "$PY" tests/borg_direction_smoke.py "$REPO/solvers/moea/libborg.so"
for game in "$REPO"/analysis/games/*.json; do
    check "game file $(basename "$game")" "$PY" -m analysis.moma_pipeline seeds --game "$game"
done

# shellcheck disable=SC2329  # called through check
check_runtime() {  # runtime.tar unpacks and runs the pipeline on its own
    local dir
    dir=$(mktemp -d "${TMPDIR:-/tmp}/moma_preflight_XXXXXX") || return 1
    tar -xf "$REPO/runtime.tar" -C "$dir" \
        && (cd "$dir/code" && export PYTHONNOUSERSITE=1 \
            && ../python/bin/python3.10 -c '
import os, sys, numpy, scipy, pandas, justice, ema_workbench, platypus
root = os.path.realpath(sys.argv[1])
outside = [m.__name__ for m in (numpy, scipy, pandas, justice, ema_workbench, platypus)
           if not os.path.realpath(m.__file__).startswith(root)]
sys.exit("loaded from outside the runtime: " + " ".join(outside) if outside else 0)' "$dir" \
            && ../python/bin/python3.10 -m analysis.moma_pipeline seeds \
            --game analysis/games/g0.json)
    local rc=$?
    rm -rf "$dir"
    return "$rc"
}
check "runtime.tar unpacks, loads only its own packages and runs" check_runtime

run="$RUNS/preflight_$(cat "$REPO/COMMIT" 2>/dev/null | cut -c1-12)_$$"
check "prepilot of g0, 3 policies, 50 members ($run)" \
    "$PY" -m analysis.moma_pipeline prepilot --game analysis/games/g0.json \
    --run "$run" --n-policies 3

mkdir -p "/scratch/$USER/logs"
for job in "smoke.sh g0" "mpi_test.sh" "driver.sh g0" "single_agent_array.sh g0"; do
    # shellcheck disable=SC2086
    check "sbatch --test-only $job" sbatch --test-only --account="$ACCOUNT" \
        --output="/scratch/$USER/logs/test-only-%j.out" analysis/hpc/$job
done

echo "preflight: $failed failed"
exit "$failed"
