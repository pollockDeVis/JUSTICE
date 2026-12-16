#!/bin/bash
# The 15 single-agent runs of a game (3 focal profiles x 5 regions), as a job
# array after the game's driver job:
#
#   sbatch --dependency=afterok:<driver job id> --kill-on-invalid-dep=yes \
#       analysis/hpc/single_agent_array.sh g0
#
# Task i runs profile i / 5 and region (agent) i % 5. The task that finds all 15
# runs DONE runs the verdict and rebuilds the bundle. A requeued task restarts its
# run from scratch; finished runs are skipped.
#SBATCH --job-name=moma_single
#SBATCH --array=0-14%5
#SBATCH --partition=compute-p2
#SBATCH --time=04:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=61
#SBATCH --cpus-per-task=1
#SBATCH --mem-per-cpu=3900M
#SBATCH --account=research-tpm-mas
#SBATCH --requeue
#SBATCH --mail-type=END,FAIL
#SBATCH --output=logs/%x-%A_%a.out
# shellcheck disable=SC2086  # $MPIRUN and $OPT_ARGS are split into words on purpose

# --- settings (environment variables override them) -----------------------------
REPO=${MOMA_REPO:-/scratch/$USER/JUSTICE}
RUNS=${MOMA_RUNS:-/scratch/$USER/moma_runs}
PY=${MOMA_PY:-$REPO/.venv/bin/python}
MODULES=${MOMA_MODULES-"2026 cpu openmpi"}
MPIRUN=${MOMA_MPIRUN-"mpirun -np ${SLURM_NTASKS:-61}"}
SINGLE_NFE=${SINGLE_NFE:-50000}                     # evaluations per island
SINGLE_HOURS=${SINGLE_HOURS:-3}                     # Borg's own limit, under --time
OPT_ARGS=${MOMA_OPT_ARGS:-}

GAME=${1:?usage: single_agent_array.sh <game>}
RUN=$RUNS/$GAME
TASK=${SLURM_ARRAY_TASK_ID:?run as a job array}
PROFILE=$(( TASK / 5 ))
AGENT=$(( TASK % 5 ))

if [ -n "$MODULES" ]; then
    # module comes from the login shell; define it if this shell lacks it
    # shellcheck source=/dev/null
    type module >/dev/null 2>&1 || source /etc/profile >/dev/null 2>&1 || true
    for m in $MODULES; do module load "$m"; done
fi
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
# Python, packages and code from the node's local disk (one archive read)
# shellcheck source=analysis/hpc/runtime.sh
source "$REPO/analysis/hpc/runtime.sh"
cd "$REPO" || exit 1
set -e -o pipefail
echo "game $GAME, profile $PROFILE, agent $AGENT, job ${SLURM_JOB_ID:-none}, $(date -Is)"

$MPIRUN $PY -m analysis.moma_pipeline single --run "$RUN" --profile "$PROFILE" \
    --agent "$AGENT" --nfe "$SINGLE_NFE" --max-time-hours "$SINGLE_HOURS" $OPT_ARGS

# The last task to finish runs the verdict (mkdir is atomic, so only one does).
n_done=$(find "$RUN/06_single" -path '*/agent_*/DONE' | wc -l)
if [ "$n_done" -eq 15 ] && mkdir "$RUN/06_single/.verdict_lock" 2>/dev/null; then
    trap 'rmdir "$RUN/06_single/.verdict_lock"' EXIT
    $PY -m analysis.moma_pipeline verdict --run "$RUN"
    $PY -m analysis.moma_pipeline bundle --run "$RUN"
fi
