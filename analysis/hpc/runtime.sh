# shellcheck shell=bash disable=SC2034  # sets REPO and PY for the sourcing script
# Sourced by the job scripts after REPO and PY are set and the modules loaded:
# unpack $REPO/runtime.tar (analysis/hpc/build_runtime.sh) onto the node's local
# disk once per job, and point REPO and PY there. Reading the environment file by
# file from /scratch costs minutes per Python process on DelftBlue; one archive
# read costs seconds. MOMA_LOCAL_RUNTIME=0, or no runtime.tar, keeps REPO and PY.
# The run folders stay on scratch (MOMA_RUNS); the local copy goes with the job.
if [ "${MOMA_LOCAL_RUNTIME:-1}" = 1 ] && [ -f "$REPO/runtime.tar" ]; then
    LOCAL=${TMPDIR:-/tmp/$USER.${SLURM_JOB_ID:-$$}}/moma_runtime
    if [ ! -x "$LOCAL/python/bin/python3.10" ]; then
        runtime_start=$(date +%s)
        rm -rf "$LOCAL.tmp" && mkdir -p "$LOCAL.tmp"
        if ! tar -xf "$REPO/runtime.tar" -C "$LOCAL.tmp" || ! mv "$LOCAL.tmp" "$LOCAL"; then
            echo "could not unpack $REPO/runtime.tar into $LOCAL" >&2
            exit 1
        fi
        echo "runtime unpacked into $LOCAL in $(( $(date +%s) - runtime_start )) s"
    fi
    REPO=$LOCAL/code
    PY=$LOCAL/python/bin/python3.10
fi
