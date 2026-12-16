#!/bin/bash
# MPI test: every stage of one game, shrunk, through the production scripts
# (driver.sh, then the 15 tasks of single_agent_array.sh one after the other), on
# 13 cores in about 20 minutes. Run it before the first driver job: a bug then
# shows after one short queue wait rather than after a long one.
#
#   sbatch analysis/hpc/mpi_test.sh [game]               (default g0)
#   SEEDING=1 sbatch analysis/hpc/mpi_test.sh            and the seeding check
#
# Interactively, after
#   srun --partition=compute-p2 --account=research-tpm-mas --ntasks=13 \
#       --cpus-per-task=1 --mem-per-cpu=3900M --time=01:00:00 --pty bash -il
# run, from the code copy:
#   MOMA_MPIRUN="srun --overlap -n 13" bash analysis/hpc/mpi_test.sh
#
# The shrunk game: the first MPI_TEST_MEMBERS climate members, two islands, the
# game's seeds, tiny budgets. If no coarse filter leaves five candidates
# (NEEDS_DECISION, likely on so small a front), the test takes five rows spread
# over the front with candidates --rows and resumes the driver. It ends with
# "MPI TEST PASSED" or "MPI TEST FAILED" and the STATUS of the run folder.
#SBATCH --job-name=moma_mpi_test
#SBATCH --partition=compute-p2
#SBATCH --time=01:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=13                 # 2 islands x (5 workers + 1 master) + 1 controller
#SBATCH --cpus-per-task=1
#SBATCH --mem-per-cpu=3900M
#SBATCH --account=research-tpm-mas
#SBATCH --output=logs/%x-%j.out

# --- settings (environment variables override them) -----------------------------
REPO=${MOMA_REPO:-/scratch/$USER/JUSTICE}
RUNS=${MOMA_RUNS:-/scratch/$USER/moma_runs}
PY=${MOMA_PY:-$REPO/.venv/bin/python}
MODULES=${MOMA_MODULES-"2026 cpu openmpi"}
NTASKS=${SLURM_NTASKS:-13}
MPIRUN=${MOMA_MPIRUN-"mpirun -np $NTASKS"}
MEMBERS=${MPI_TEST_MEMBERS:-5}
NFE=${MPI_TEST_NFE:-200}            # evaluations per island, pilot and joint
SINGLE=${MPI_TEST_SINGLE_NFE:-100}  # evaluations per island, single-agent runs
SEEDING=${SEEDING:-0}

GAME=${1:-g0}
TEST=$RUNS/mpi_test_${GAME}_${SLURM_JOB_ID:-$$}
TINY=$TEST/games/$GAME.json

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
set -o pipefail
mkdir -p "$TEST/games"
started=$(date +%s)
echo "MPI test of $GAME in $TEST, job ${SLURM_JOB_ID:-none} on $(hostname), $(date -Is)"
echo "code: $REPO ($(cat COMMIT 2>/dev/null || git rev-parse --short HEAD 2>/dev/null))"
echo "launcher: $MPIRUN; mpirun is $(command -v mpirun || echo missing)"
mpirun --version 2>/dev/null | head -1
cat solvers/moea/build_info.txt 2>/dev/null | head -3

failed=0
fail() { echo "FAILED: $*"; failed=1; }
phase() { echo; echo "=== $* ($(( $(date +%s) - started )) s)"; }

# --- the shrunk game -----------------------------------------------------------------
phase "shrunk game"
"$PY" - "$REPO/analysis/games/$GAME.json" "$TINY" "$MEMBERS" "$NFE" <<'EOF' || exit 1
import json, sys
source, target, members, nfe = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
config = json.load(open(source))
config["climate_ensemble_members"] = config["climate_ensemble_members"][:members]
config["game"].update(islands=2, nfe_per_island=nfe, pilot_nfe_per_island=nfe)
json.dump(config, open(target, "w"), indent=1)
print(f"{target}: {members} members, 2 islands, {nfe} evaluations per island, "
      f"seeds {config['game']['seeds']}")
EOF

# --- the driver, as in production ------------------------------------------------------
driver() {
    MOMA_MODULES="" MOMA_RUNS="$TEST" MOMA_GAME_FILE="$TINY" MOMA_PY="$PY" \
        MOMA_MPIRUN="$MPIRUN" PILOT_HOURS=0.1 JOINT_HOURS=0.1 \
        WORKERS=$(( NTASKS - 1 )) REEVAL_WORKERS=2 REEVAL_PAYOFF=0 \
        MOMA_OPT_ARGS="--snapshot-every 50 --log-evaluations" \
        bash analysis/hpc/driver.sh "$GAME"
}
phase "driver.sh"
driver
code=$?
if [ "$code" -eq 3 ]; then
    phase "candidates: NEEDS_DECISION, taking five rows spread over the front"
    rows=$("$PY" -c "
import numpy as np, pandas as pd, sys
n = len(pd.read_csv(sys.argv[1]))
print(*np.linspace(0, n - 1, 5).round().astype(int)) if n >= 5 else sys.exit(1)
" "$TEST/$GAME/02_reference/front.csv") || { fail "the front has fewer than five rows"; rows=""; }
    if [ -n "$rows" ]; then
        # shellcheck disable=SC2086  # five numbers
        "$PY" -m analysis.moma_pipeline candidates --run "$TEST/$GAME" --rows $rows \
            && { phase "driver.sh, resumed"; driver; code=$?; }
    fi
fi
[ "$code" -eq 0 ] || fail "driver.sh exited with $code"

# --- the 15 single-agent tasks, one after the other ------------------------------------
if [ "$failed" -eq 0 ]; then
    for task in $(seq 0 14); do
        phase "single_agent_array.sh, task $task"
        SLURM_ARRAY_TASK_ID=$task MOMA_MODULES="" MOMA_RUNS="$TEST" MOMA_PY="$PY" \
            MOMA_MPIRUN="$MPIRUN" SINGLE_NFE="$SINGLE" SINGLE_HOURS=0.05 \
            bash analysis/hpc/single_agent_array.sh "$GAME" \
            || { fail "single-agent task $task"; break; }
    done
    [ -f "$TEST/$GAME/06_single/DONE.verdict" ] || fail "no verdict"
fi

# --- the seeding check (fix 5) -------------------------------------------------------------
if [ "$SEEDING" = 1 ]; then
    phase "seeding check: three pilots, seeds 42, 42, 43"
    for tag in A:42 B:42 C:43; do
        name=${tag%%:*}
        "$PY" -c "
import json, sys
c = json.load(open(sys.argv[1])); c['game']['seeds'] = [int(sys.argv[2])]
json.dump(c, open(sys.argv[3], 'w'), indent=1)
" "$TINY" "${tag##*:}" "$TEST/games/seed_$name.json"
        "$PY" -m analysis.moma_pipeline prepilot --game "$TEST/games/seed_$name.json" \
            --run "$TEST/seed_$name" --n-policies 4 >/dev/null || fail "prepilot $name"
        $MPIRUN "$PY" -m analysis.moma_pipeline pilot --run "$TEST/seed_$name" --nfe 40 \
            --log-evaluations || fail "seeding pilot $name"
    done
    "$PY" analysis/check_seeding.py "$TEST/seed_A" "$TEST/seed_B" "$TEST/seed_C" \
        --first 20 || fail "seeding check"
fi

# --- summary ---------------------------------------------------------------------------------
phase "summary"
cat "$TEST/$GAME/STATUS" 2>/dev/null
echo "evaluations logged: $(cat "$TEST/$GAME"/01_pilot/evaluations/*.txt 2>/dev/null | wc -l)"
ls "$TEST/$GAME"/*.tar.gz 2>/dev/null
echo "run folder: $TEST/$GAME"
[ -n "${SLURM_JOB_ID:-}" ] && echo "memory: sacct -j $SLURM_JOB_ID --format=JobID,Elapsed,MaxRSS"
if [ "$failed" -eq 0 ]; then
    echo "MPI TEST PASSED in $(( $(date +%s) - started )) s"
else
    echo "MPI TEST FAILED after $(( $(date +%s) - started )) s"
fi
exit "$failed"
