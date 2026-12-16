"""
Check in which direction an optimization archive was optimized.

An epsilon-dominance archive from a correct run is epsilon-nondominated in the
declared directions. If most of its rows are dominated when the welfare objectives
are maximized, but all rows are nondominated when they are minimized, the optimizer
minimized welfare (known issue 7). Run this on the archive of a short pilot run
before launching the long jobs.

Usage, from the repository root:

    python analysis/check_archive_direction.py ARCHIVE.csv \
        --objectives macro_welfare_R5ASIA macro_welfare_R5LAM macro_welfare_R5MAF \
                     macro_welfare_R5OECD macro_welfare_R5REF fraction_above_threshold \
        --maximize macro_welfare_R5ASIA macro_welfare_R5LAM macro_welfare_R5MAF \
                   macro_welfare_R5OECD macro_welfare_R5REF \
        --epsilons 10 10 10 10 10 0.01

ARCHIVE.csv must come from one run: its final archive or one island's runtime snapshot
(e.g. mm_0/200000.csv). Archives merged across runs are not epsilon-nondominated
in any direction, so the check reports UNCLEAR for them.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repository root
from solvers.convergence.pareto import eps_sort  # noqa: E402


def n_eps_nondominated(values: np.ndarray, epsilons, maximize_idx) -> int:
    table = np.hstack([np.arange(len(values))[:, None], values]).tolist()
    result = eps_sort(
        table,
        objectives=list(range(1, values.shape[1] + 1)),
        epsilons=list(epsilons),
        maximize=[i + 1 for i in maximize_idx],
    )
    return len(result)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("archive")
    parser.add_argument("--objectives", nargs="+", required=True)
    parser.add_argument("--maximize", nargs="*", default=[])
    parser.add_argument("--epsilons", nargs="+", type=float, required=True)
    args = parser.parse_args()

    df = pd.read_csv(args.archive)
    values = df[args.objectives].to_numpy(dtype=float)
    declared = [args.objectives.index(name) for name in args.maximize]

    as_declared = n_eps_nondominated(values, args.epsilons, declared)
    flipped = n_eps_nondominated(values, args.epsilons, [])
    print(f"rows: {len(values)}")
    print(f"epsilon-nondominated in the declared directions: {as_declared}")
    print(f"epsilon-nondominated with every objective minimized: {flipped}")
    if as_declared == len(values):
        print("OK: the archive is consistent with the declared directions.")
    elif flipped == len(values):
        print("PROBLEM: the archive was optimized with every objective minimized.")
    else:
        print("UNCLEAR: check the epsilons and the objective columns.")


if __name__ == "__main__":
    main()
