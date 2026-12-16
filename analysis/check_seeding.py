"""
The seeding check of fix 5 (01_moma_plan.md, section 6.7): does the Borg seed that
run_optimization sets before solveMPI decide the initial populations?

Three runs of the same optimization with --log-evaluations: A and B with one seed,
C with another. Per island, the first decision vectors its master sent (the
evaluation log sorted by start time; the first population-size of them are the
initial population) are compared as sets:

- A = B and A != C, and the islands of A differ from each other: the seeding works.
- A != B: Borg reseeds after the Python call; the seed has no effect.
- the islands of A are equal: every island starts from the same population.

Usage, from the repository root:

    python analysis/check_seeding.py RUN_A RUN_B RUN_C [--stage 01_pilot] [--first 100]

RUN_* are run folders (or the optimization folders themselves) that hold
evaluations/island_<i>_rank_<r>.txt.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path


def initial_vectors(folder: Path, first: int) -> dict[int, set[tuple[str, ...]]]:
    """Per island, the first `first` decision vectors by start time, as text."""
    logs = sorted((Path(folder) / "evaluations").glob("island_*_rank_*.txt"))
    if not logs:
        raise FileNotFoundError(f"no evaluation logs in {folder}/evaluations")
    lines: dict[int, list[tuple[float, tuple[str, ...]]]] = defaultdict(list)
    for log in logs:
        island = int(log.stem.split("_")[1])
        for line in log.read_text().splitlines():
            if line.strip():
                start, *values = line.split()
                lines[island].append((float(start), tuple(values)))
    return {island: {v for _, v in sorted(rows)[:first]}
            for island, rows in sorted(lines.items())}


def compare(a: dict, b: dict, c: dict) -> dict:
    islands = sorted(a)
    same_ab = all(a[i] == b.get(i) for i in islands)
    differ_ac = all(a[i] != c.get(i) for i in islands)
    pairs = [(i, j) for i in islands for j in islands if i < j]
    islands_differ = all(a[i] != a[j] for i, j in pairs)
    if not same_ab:
        verdict = "A != B: Borg reseeds after the Python call; the seed has no effect"
    elif not differ_ac:
        verdict = "A = C: the seed does not change the initial populations"
    elif pairs and not islands_differ:
        verdict = "seeded, but some islands start from the same population"
    else:
        verdict = "the seeding works: A = B, A != C, and the islands differ"
    return {
        "islands": islands,
        "vectors_per_island": {i: len(a[i]) for i in islands},
        "A_equals_B": same_ab,
        "A_differs_from_C": differ_ac,
        "islands_of_A_differ": islands_differ,
        "identical_island_pairs_in_A": [[i, j] for i, j in pairs if a[i] == a[j]],
        "verdict": verdict,
    }


def _folder(run: str, stage: str) -> Path:
    path = Path(run)
    return path if (path / "evaluations").is_dir() else path / stage


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("runs", nargs=3, metavar="RUN", help="A, B (same seed), C")
    parser.add_argument("--stage", default="01_pilot")
    parser.add_argument("--first", type=int, default=100,
                        help="vectors per island to compare (the population size)")
    args = parser.parse_args(argv)
    a, b, c = (initial_vectors(_folder(r, args.stage), args.first) for r in args.runs)
    result = compare(a, b, c)
    print(json.dumps(result, indent=2))
    return 0 if result["verdict"].startswith("the seeding works") else 1


if __name__ == "__main__":
    sys.exit(main())
