"""How much do the results depend on the five candidates?

The candidates come from a coarse filter on the front of the joint optimization. Several
filters leave exactly five candidates, and the cluster job took the finest one. This script
goes through all of them. For each set of five it finds the outcome when every region values
only its own welfare, with the welfare definition of that experiment. For the baseline it
also simulates all 3,125 combinations of three other sets.

Reads the six objective columns of each Pareto front and the parameters of the policies in the sets.
About 2 hours on one core:
    python analysis/check_moma_other_candidates.py [number of processes]
Writes other_candidates.csv and baseline_other_candidates_<1,2,3>.csv.gz
to data/moma_paper/input/welfare_definitions.
"""
import itertools
import json
import os
import sys
from multiprocessing import Pool
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "data/moma_paper/input"
sys.path.insert(0, str(ROOT / "solvers/convergence"))
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)  # the model reads data/input relative to this folder

import numpy as np
import pandas as pd

EXPERIMENTS = ["baseline", "income_groups", "zero_discounting_developing", "zero_discounting_all",
               "income_groups_regional_discounting"]
SHARE = "fraction_above_threshold"
OBJECTIVES = [f"macro_welfare_{r}" for r in ("R5ASIA", "R5LAM", "R5MAF", "R5OECD", "R5REF")] + [SHARE]
PARTS = [("center", 15), ("radii", 15), ("weights", 5)]
OUT = INPUT / "welfare_definitions"


def sets_of_five(key):
    """Every distinct set of five policies left by a filter, as rows of the front."""
    from pareto import eps_sort

    folder = INPUT / key / "03_reference"
    params = pd.read_csv(folder / "front_set_policies.csv", index_col="row")
    front = pd.read_csv(folder / "front_objectives.csv.gz").join(params)  # parameters only for rows in a set
    record = json.loads((folder / "filter.json").read_text())
    values = front[OBJECTIVES].to_numpy(float)
    ranges = np.ptp(values[:, :5], axis=0)
    table = np.hstack([np.arange(len(values))[:, None], values]).tolist()
    found = {}
    for size, row in record["grid_counts"].items():
        for step, count in row.items():
            if count == 5:
                epsilons = [float(r * float(size)) for r in ranges] + [float(step)]
                kept = eps_sort(table, objectives=list(range(1, 7)), epsilons=epsilons, maximize=[1, 2, 3, 4, 5])
                rows = tuple(sorted(int(r[0]) for r in kept))
                found.setdefault(rows, []).append((float(size), float(step)))
    chosen = tuple(sorted(record["chosen"]["rows"]))
    assert chosen in found
    return front, found, chosen


def simulator(key, policies):
    from justice.util.pareto_nash_simulate import NashProfileSimulator

    config = json.loads((INPUT / key / "config.json").read_text())
    bank = np.array([policies[[f"{p} {i} {j}" for p, n in PARTS for j in range(n)]].to_numpy(float) for i in range(5)])
    return NashProfileSimulator(bank, config, mapping_base_path="data/input")


def welfare_only(task):
    """Regions switch one after another to the candidate with the highest own welfare, until nobody moves."""
    key, policies = task
    sim, seen = simulator(key, policies), {}

    def objectives(actions):
        if actions not in seen:
            seen[actions] = np.array(sim.simulate(list(actions))[0], float)
        return seen[actions]

    state = (0,) * 5
    for _ in range(12):
        new = state
        for i in range(5):
            new = max((new[:i] + (k,) + new[i + 1:] for k in range(5)), key=lambda a: objectives(a)[i])
        if new == state:
            return state, objectives(state)[5]
        state = new
    raise RuntimeError(f"{key}: regions keep moving")


def combination(task):
    from justice.util.regional_configuration import aggregate_by_macro_region

    policies, chunk = task
    sim, rows = simulator("baseline", policies), []
    for actions in chunk:
        objectives, data = sim.simulate(list(actions))
        total = lambda x: aggregate_by_macro_region(x[:, 10:86], sim.region_to_macro)  # 2025 to 2100
        cost = (100 * total(data["abatement_cost"]) / total(data["gross_economic_output"])).mean((1, 2))
        rows.append({**{f"a{i}": a for i, a in enumerate(actions)}, **{f"welfare_{i}": w for i, w in enumerate(objectives[:5])},
                     SHARE: objectives[5], **{f"abatement_{i}": c for i, c in enumerate(cost)}})
    return rows


if __name__ == "__main__":
    table, fronts = [], {}
    with Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 2) as pool:
        for key in EXPERIMENTS:
            fronts[key], found, chosen = sets_of_five(key)
            outcomes = pool.map(welfare_only, [(key, fronts[key].iloc[list(rows)]) for rows in found], chunksize=1)
            for (rows, filters), (actions, share) in zip(found.items(), outcomes):
                shares = fronts[key].iloc[list(rows)][SHARE]
                table.append({"experiment": key, "rows": " ".join(map(str, rows)), "filters": len(filters), "chosen": rows == chosen,
                              "lowest_candidate_share": shares.min(), "highest_candidate_share": shares.max(),
                              "actions": " ".join(map(str, actions)), "welfare_only_share": share})
            print(key, len(found), "sets", flush=True)
        table = pd.DataFrame(table)
        table.to_csv(OUT / "other_candidates.csv", index=False)
        others = table[(table.experiment == "baseline") & ~table.chosen].sort_values(["welfare_only_share", "rows"])
        for n, part in enumerate((1 / 6, 1 / 2, 5 / 6), 1):  # low, middle and high in the order of the welfare-only share
            rows = [int(r) for r in others.iloc[round(part * (len(others) - 1))].rows.split()]
            chunks = np.array_split(list(itertools.product(range(5), repeat=5)), 125)
            parts = pool.map(combination, [(fronts["baseline"].iloc[rows], c.tolist()) for c in chunks], chunksize=1)
            pd.DataFrame(sum(parts, [])).to_csv(OUT / f"baseline_other_candidates_{n}.csv.gz", index=False)
            print("baseline set", n, "done", flush=True)
