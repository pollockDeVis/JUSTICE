"""
Set the MOMA epsilons from a pilot run (fix 6).

The welfare epsilon of 10 was sized for the old front (welfare minimized by mistake)
and for linear utility; with isoelastic utility the regional welfare is about -100
and varies by hundredths. After a short pilot with all fixes, this script:

1. checks that each island archive was optimized in the declared directions
   (as analysis/check_archive_direction.py);
2. takes the epsilon-nondominated front of the islands' final archives and
   proposes epsilons: 1% of each region's welfare range on the front, and 0.01 for
   the fraction above 2 C (it moves in steps of 0.02 with 50 SOWs);
3. searches the coarse filter that picks the five candidate policies (notebook
   section 1b): epsilons, as a share of each region's welfare range and as a
   fraction step, that leave exactly five policies. If none does, the front is too
   narrow for five strategies per region; stop and discuss before going on.

Usage, from the repository root:

    python analysis/pilot_epsilons.py mm_0/20000.csv mm_1/20000.csv ... \
        --pilot-epsilons 0.001 0.001 0.001 0.001 0.001 0.01
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repository root
from solvers.convergence.pareto import eps_sort  # noqa: E402

WELFARE = [
    "macro_welfare_R5ASIA",
    "macro_welfare_R5LAM",
    "macro_welfare_R5MAF",
    "macro_welfare_R5OECD",
    "macro_welfare_R5REF",
]
FRACTION = "fraction_above_threshold"
OBJECTIVES = WELFARE + [FRACTION]
MAXIMIZE = list(range(len(WELFARE)))  # the welfare objectives
N_CANDIDATES = 5
WELFARE_SHARE = 0.01  # welfare epsilon: 1% of the range on the front
FRACTION_EPSILON = 0.01
COARSE_WELFARE_SHARES = tuple(np.round(np.arange(0.05, 1.01, 0.05), 2))
COARSE_FRACTION_EPSILONS = tuple(np.round(np.arange(0.02, 0.41, 0.02), 2))


def nondominated(values: np.ndarray, epsilons, maximize=MAXIMIZE) -> np.ndarray:
    """Row indices of the epsilon-nondominated rows (eps_sort, as notebook 1b)."""
    table = np.hstack([np.arange(len(values))[:, None], values]).tolist()
    rows = eps_sort(
        table,
        objectives=list(range(1, values.shape[1] + 1)),
        epsilons=list(epsilons),
        maximize=[i + 1 for i in maximize],
    )
    return np.sort(np.array([int(r[0]) for r in rows], dtype=int))


def direction_check(values: np.ndarray, epsilons) -> str:
    """"ok", "minimized" (all objectives were minimized) or "unclear"."""
    if len(nondominated(values, epsilons)) == len(values):
        return "ok"
    if len(nondominated(values, epsilons, maximize=[])) == len(values):
        return "minimized"
    return "unclear"


def propose_epsilons(front: np.ndarray) -> list[float]:
    """1% of each welfare range on the front, and the fraction epsilon."""
    ranges = front[:, : len(WELFARE)].max(axis=0) - front[:, : len(WELFARE)].min(axis=0)
    return [float(r * WELFARE_SHARE) for r in ranges] + [FRACTION_EPSILON]


def coarse_filters(front: np.ndarray) -> list[dict]:
    """Coarse filters that leave exactly N_CANDIDATES policies on the front."""
    ranges = front[:, : len(WELFARE)].max(axis=0) - front[:, : len(WELFARE)].min(axis=0)
    found = []
    for share in COARSE_WELFARE_SHARES:
        for fraction_epsilon in COARSE_FRACTION_EPSILONS:
            epsilons = [float(r * share) for r in ranges] + [float(fraction_epsilon)]
            rows = nondominated(front, epsilons)
            if len(rows) == N_CANDIDATES:
                found.append({"welfare_share": float(share), "fraction_epsilon": float(fraction_epsilon),
                              "epsilons": epsilons, "rows": rows.tolist()})
    return found


def analyse(archives: list[pd.DataFrame], pilot_epsilons) -> dict:
    checks = [direction_check(a[OBJECTIVES].to_numpy(float), pilot_epsilons) for a in archives]
    merged = pd.concat(archives, ignore_index=True)[OBJECTIVES].to_numpy(float)
    front = merged[nondominated(merged, pilot_epsilons)]
    ranges = front.max(axis=0) - front.min(axis=0)
    return {
        "direction_checks": checks,
        "front_size": int(len(front)),
        "ranges": dict(zip(OBJECTIVES, ranges.tolist())),
        "proposed_epsilons": propose_epsilons(front),
        "coarse_filters": coarse_filters(front),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("archives", nargs="+", help="final archive CSV of each island")
    parser.add_argument("--pilot-epsilons", nargs=len(OBJECTIVES), type=float, required=True)
    args = parser.parse_args()

    result = analyse([pd.read_csv(p) for p in args.archives], args.pilot_epsilons)
    for path, check in zip(args.archives, result["direction_checks"]):
        print(f"{path}: {check}")
    print(f"\nfront: {result['front_size']} policies; ranges:")
    for name, value in result["ranges"].items():
        print(f"  {name:28s} {value:.6g}")
    print("\nproposed epsilons:", [float(f"{e:.2g}") for e in result["proposed_epsilons"]])
    if result["coarse_filters"]:
        print(f"\ncoarse filters with exactly {N_CANDIDATES} policies (share of welfare range, fraction step):")
        for f in result["coarse_filters"]:
            print(f"  {f['welfare_share']:.2f}, {f['fraction_epsilon']:.2f} -> rows {f['rows']}")
    else:
        print(f"\nNo coarse filter leaves exactly {N_CANDIDATES} policies: the front is too "
              "narrow for five strategies per region. Discuss before going on.")
    if any(c != "ok" for c in result["direction_checks"]):
        print("\nWARNING: not every archive is consistent with the declared directions.")


if __name__ == "__main__":
    main()
