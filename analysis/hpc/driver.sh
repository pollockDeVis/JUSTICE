#!/bin/bash
# One game of the MOMA rerun, all stages in order, on one node.
#
#   mkdir -p logs && sbatch --job-name=moma_g0 analysis/hpc/driver.sh g0
#
# Resubmitting the same command resumes at the first stage without its DONE
# marker (analysis/moma_pipeline). The job stops at the first failed stage, and at
# candidates if no coarse filter leaves five policies (NEEDS_DECISION, exit 3);
# STATUS in the run folder says where. Set the walltime with sbatch --time: about
# 24 hours for g0 (two seeds), 12 for the other games.
#SBATCH --partition=compute-p2
#SBATCH --time=24:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=61                 # 5 islands x (11 workers + 1 master) + 1 controller
#SBATCH --cpus-per-task=1
#SBATCH --mem-per-cpu=3900M         # if rejected: --exclusive --mem=0, as mm_borg_exclusive.sh
#SBATCH --account=research-tpm-mas
#SBATCH --requeue
#SBATCH --mail-type=END,FAIL
#SBATCH --output=logs/%x-%j.out
# shellcheck disable=SC2086  # $MPIRUN and $OPT_ARGS are split into words on purpose

# --- settings (environment variables override them) -----------------------------
REPO=${MOMA_REPO:-/scratch/$USER/JUSTICE}           # the code copy of this game's tag
RUNS=${MOMA_RUNS:-/scratch/$USER/moma_runs}
PY=${MOMA_PY:-$REPO/.venv/bin/python}
MODULES=${MOMA_MODULES-"2026 cpu openmpi"}              # module load, in order; "" for none
MPIRUN=${MOMA_MPIRUN-"mpirun -np ${SLURM_NTASKS:-61}"}
PILOT_HOURS=${PILOT_HOURS:-1}                       # Borg's own limit for the pilot
JOINT_HOURS=${JOINT_HOURS:-8}                       # and for each joint seed
WORKERS=${WORKERS:-$(( ${SLURM_NTASKS:-61} - 1 ))}  # payoff table processes
REEVAL_WORKERS=${REEVAL_WORKERS:-30}                # about 6 GB each (1001 members)
REEVAL_PAYOFF=${REEVAL_PAYOFF:-1}                   # 1: also the payoff table on 1001 (X3)
OPT_ARGS=${MOMA_OPT_ARGS:-}                         # extra pilot/joint arguments
SNAPSHOT_EVERY=${SNAPSHOT_EVERY:-}                  # evaluations between Borg snapshots (pipeline default 1000)
ONLY_SEED=${ONLY_SEED:-}                            # run only this joint seed, then stop (a job per seed)
if [ -n "$SNAPSHOT_EVERY" ]; then OPT_ARGS="$OPT_ARGS --snapshot-every $SNAPSHOT_EVERY"; fi

GAME=${1:?usage: driver.sh <game>, for example g0}
GAME_FILE=${MOMA_GAME_FILE:-$REPO/analysis/games/$GAME.json}
RUN=$RUNS/$GAME

# --- environment -----------------------------------------------------------------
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
mkdir -p "$RUN"
set -e -o pipefail
stage() { $PY -m analysis.moma_pipeline "$@"; }
echo "game $GAME, run folder $RUN, job ${SLURM_JOB_ID:-none} on $(hostname), $(date -Is)"

# --- stages ------------------------------------------------------------------------
stage prepilot --game "$GAME_FILE" --run "$RUN"
$MPIRUN $PY -m analysis.moma_pipeline pilot --run "$RUN" --max-time-hours "$PILOT_HOURS" $OPT_ARGS
stage epsilons --run "$RUN"
SEEDS=$(stage seeds --game "$GAME_FILE")
if [ -n "$ONLY_SEED" ]; then SEEDS=$ONLY_SEED; fi
for SEED in $SEEDS; do
    $MPIRUN $PY -m analysis.moma_pipeline joint --run "$RUN" --seed "$SEED" \
        --max-time-hours "$JOINT_HOURS" $OPT_ARGS
done
if [ -n "$ONLY_SEED" ]; then   # the unfiltered run afterwards does reference to bundle
    # Borg's own time limit ends a run quietly with a short archive and exit 0, so a seed
    # that stopped early would still pass afterok. Every island must have written the
    # snapshot of the last evaluation; if not, fail this job so the next one does not start.
    if ! grep "^joint_seed_$ONLY_SEED " "$RUN/STATUS" | tail -n 1 | grep -q " DONE "; then
        echo "seed $ONLY_SEED: no 'joint_seed_$ONLY_SEED DONE' in STATUS; check the outputs before any resubmit (a rerun empties the seed folder)"
        exit 5
    fi
    NFE=$($PY -c "import json,sys;print(json.load(open(sys.argv[1]))['game']['nfe_per_island'])" "$RUN/config.json")
    ISLANDS=$($PY -c "import json,sys;print(json.load(open(sys.argv[1]))['game']['islands'])" "$RUN/config.json")
    n=$(ls "$RUN/02_joint/seed_$ONLY_SEED"/mm_intermediate/mm_*/"$NFE.csv" 2>/dev/null | wc -l) || true
    if [ "$n" -ne "$ISLANDS" ]; then
        echo "seed $ONLY_SEED: only $n of $ISLANDS islands wrote the $NFE snapshot (time limit?); not trusting this run"
        exit 4
    fi
    echo "game $GAME seed $ONLY_SEED done, $ISLANDS islands reached $NFE, $(date -Is)"
    exit 0
fi
stage reference --run "$RUN"
stage candidates --run "$RUN"       # exit 3 (NEEDS_DECISION) stops the job here
stage payoff --run "$RUN" --workers "$WORKERS"
stage equilibria --run "$RUN"
if stage reevaluate --help >/dev/null 2>&1; then  # B7, once the code copy has it
    PAYOFF_ARG=""
    [ "$REEVAL_PAYOFF" = 1 ] && PAYOFF_ARG="--payoff"
    stage reevaluate --run "$RUN" --workers "$REEVAL_WORKERS" $PAYOFF_ARG
fi
stage convergence --run "$RUN"
stage bundle --run "$RUN"
echo "game $GAME done, $(date -Is)"
