"""Rebuild every generated file of the MOMA paper from data/moma_paper/input.

    python analysis/reproduce_moma_paper.py             figures and tables
    python analysis/reproduce_moma_paper.py --checks    also rebuild the check files first (several hours)

The generated files go to data/moma_paper/generated. Open the two MOMA notebooks afterwards.
"""
import argparse
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS = ["baseline", "survey_discounting", "demographic_discounting", "income_groups",
               "income_groups_regional_discounting", "zero_discounting_developing", "zero_discounting_all"]
# these write their results back into data/moma_paper/input, in this order
CHECKS = ["welfare_definitions", "other_candidates", "single_region_deviation",
          "single_region_gain", "switch_together", "welfare_only_outcomes"]


def run(script, *arguments):
    print(f"\n=== {script} {' '.join(arguments)}", flush=True)
    paths = os.pathsep.join(filter(None, [str(ROOT), os.environ.get("PYTHONPATH")]))
    # one thread per process, the scripts run several processes side by side
    env = {**os.environ, "PYTHONPATH": paths, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}
    subprocess.run([sys.executable, str(ROOT / "analysis" / script), *arguments], cwd=ROOT, env=env, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checks", action="store_true", help="also rebuild the check files in input/")
    args = parser.parse_args()
    (ROOT / "data/moma_paper/generated").mkdir(parents=True, exist_ok=True)
    if args.checks:
        for name in CHECKS:
            run(f"check_moma_{name}.py")
    for experiment in EXPERIMENTS:
        run("prepare_moma_pathways.py", "--experiment", experiment)
    for name in ("burden", "deciles", "same_warming", "switch_test", "experiment_spending",
                 "experiment_burden", "experiment_deciles", "experiment_outcomes"):
        run(f"prepare_moma_{name}.py")
    # a fresh cache each time, so no old result is reused
    with tempfile.TemporaryDirectory() as cache:
        run("prepare_moma_single_region_outcomes.py", "--cache", cache)
        run("prepare_moma_borrowed_policies.py", "--cache", cache)


if __name__ == "__main__":
    main()
