"""
End-to-end check that Borg maximizes the objectives declared as maximized.

Needs a compiled serial Borg library (libborg.dylib on macOS, libborg.so on Linux).
Run from the repository root:

    python tests/borg_direction_smoke.py solvers/moea/libborg.dylib

Problem: x0 and x1 in [0, 1]; maximize f0 = x0 and minimize f1 = x1. The only
Pareto-optimal point is (1, 0). Before the fix, Borg minimized f0 and returned
solutions with x0 near 0.
"""

import sys
from pathlib import Path

from platypus import Problem, Real

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repository root
from solvers.moea.borg_platypus_adapter import BorgMOEA  # noqa: E402


def main(library_path: str) -> int:
    problem = Problem(2, 2)
    problem.types[:] = Real(0.0, 1.0)
    problem.directions[0] = Problem.MAXIMIZE
    problem.directions[1] = Problem.MINIMIZE
    problem.function = lambda x: [x[0], x[1]]

    algorithm = BorgMOEA(
        problem,
        epsilons=[0.01, 0.01],
        borg_library_path=library_path,
        seed=12345,
        direct_evaluation=False,
    )
    algorithm.run(5000)

    f0 = [s.objectives[0] for s in algorithm.result]
    f1 = [s.objectives[1] for s in algorithm.result]
    print(f"archive size {len(f0)}; max f0 = {max(f0):.4f} (want near 1); "
          f"min f1 = {min(f1):.4f} (want near 0)")

    ok = max(f0) > 0.95 and min(f1) < 0.05
    print("PASS: Borg maximized f0" if ok else "FAIL: Borg did not maximize f0")
    return 0 if ok else 1


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print(__doc__)
        sys.exit(2)
    sys.exit(main(sys.argv[1]))
