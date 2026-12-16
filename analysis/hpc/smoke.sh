#!/bin/bash
# Smoke job: the first stages of the pipeline on the cluster, in a fresh run
# folder, with Borg's own time limit and the evaluation log. It shows that MPI,
# MM-Borg, maxTime and the snapshot interval work, and measures the throughput.
#
#   mkdir -p logs && sbatch analysis/hpc/smoke.sh [game]      (default g0)
#
# Read afterwards: the "evaluations" line at the end of the log, sacct MaxRSS, and
# 01_pilot/ of the run folder (final_archive.csv, mm_intermediate/, DONE).
#SBATCH --job-name=moma_smoke
#SBATCH --partition=compute-p2
#SBATCH --time=00:30:00
#SBATCH --nodes=1
#SBATCH --ntasks=61
#SBATCH --cpus-per-task=1
#SBATCH --mem-per-cpu=3900M
#SBATCH --account=research-tpm-mas
#SBATCH --output=logs/%x-%j.out
# shellcheck disable=SC2086  # $MPIRUN is split into words on purpose

REPO=${MOMA_REPO:-/scratch/$USER/JUSTICE}
RUNS=${MOMA_RUNS:-/scratch/$USER/moma_runs}
PY=${MOMA_PY:-$REPO/.venv/bin/python}
MODULES=${MOMA_MODULES-"2026 cpu openmpi"}
MPIRUN=${MOMA_MPIRUN-"mpirun -np ${SLURM_NTASKS:-61}"}
SMOKE_HOURS=${SMOKE_HOURS:-0.1}                    # Borg stops itself after this

GAME=${1:-g0}
GAME_FILE=$REPO/analysis/games/$GAME.json
RUN=$RUNS/smoke_${GAME}_${SLURM_JOB_ID:-local}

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
echo "smoke $GAME in $RUN, job ${SLURM_JOB_ID:-none} on $(hostname), $(date -Is)"
echo "Borg symbols:"
nm -D solvers/moea/libborgmm.so \
    | grep -E "ms_max_time|output_frequency|output_evaluations|Random_seed" || true

$PY -m analysis.moma_pipeline prepilot --game "$GAME_FILE" --run "$RUN"
start=$(date +%s)
$MPIRUN $PY -m analysis.moma_pipeline pilot --run "$RUN" --nfe 1000000 \
    --max-time-hours "$SMOKE_HOURS" --log-evaluations
seconds=$(( $(date +%s) - start ))
n=$(cat "$RUN"/01_pilot/evaluations/*.txt 2>/dev/null | wc -l || true)
echo "evaluations: $n in $seconds s with $(( ${SLURM_NTASKS:-61} - 6 )) workers (start-up included)"
$PY -m analysis.moma_pipeline epsilons --run "$RUN"
cat "$RUN/STATUS"
