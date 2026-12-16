#!/bin/bash
# The state of every game of the MOMA rerun and of your jobs, for a check-in:
#
#   analysis/hpc/status.sh            all games under $MOMA_RUNS
#   analysis/hpc/status.sh g0 g1      some of them
#
# Resume a failed game by resubmitting its driver; the finished stages are skipped.
RUNS=${MOMA_RUNS:-/scratch/$USER/moma_runs}

if [ $# -gt 0 ]; then
    games=("$@")
else
    games=()
    for dir in "$RUNS"/*/; do [ -d "$dir" ] && games+=("$(basename "$dir")"); done
fi

for game in "${games[@]}"; do
    echo "== $game ($RUNS/$game)"
    if [ -f "$RUNS/$game/STATUS" ]; then
        sed 's/^/   /' "$RUNS/$game/STATUS"
        grep -q -E ' (FAILED|NEEDS_DECISION) ' "$RUNS/$game/STATUS" \
            && echo "   !! needs attention: see the log and $RUNS/$game/manifest.json"
    else
        echo "   no STATUS yet"
    fi
done

if command -v squeue >/dev/null 2>&1; then
    echo "== jobs"
    squeue -u "$USER" -o "%.12i %.20j %.9T %.10M %.10l %.20S %R"
    echo "== finished in the last 3 days"
    sacct -u "$USER" -S "$(date -d '3 days ago' +%F)" -X \
        --format=JobID%14,JobName%20,State%12,Elapsed,ExitCode 2>/dev/null | tail -n 20
fi
