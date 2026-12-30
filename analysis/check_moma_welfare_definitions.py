"""Judge the same policies with the welfare definition of other experiments.

For each experiment in SETS, all 3,125 combinations of its five candidates are simulated
and the welfare of every region is computed with the definition of each experiment.
The supplement notebook reads the baseline set.

About 30 minutes per set on one core:
    python analysis/check_moma_welfare_definitions.py [number of processes]
Writes data/moma_paper/input/welfare_definitions/<set>.csv.gz.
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
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)  # the model reads data/input relative to this folder

import numpy as np
import pandas as pd

from justice.util.moma_options import MomaOptions
from justice.util.pareto_nash_simulate import NashProfileSimulator, build_policy_bank_from_5row_csv
from justice.util.regional_configuration import aggregate_by_macro_region

DEFINITIONS = ["baseline", "survey_discounting", "demographic_discounting", "income_groups",
               "income_groups_regional_discounting", "zero_discounting_developing", "zero_discounting_all"]
SETS = ["baseline", "income_groups", "zero_discounting_all"]
CONFIGS = {key: json.loads((INPUT / key / "config.json").read_text()) for key in DEFINITIONS}
YEARS = slice(10, 86)  # 2025 to 2100
COMBINATIONS = list(itertools.product(range(5), repeat=5))
simulators = {}


def simulator(key):
    if key not in simulators:
        simulators.clear()
        bank, config = build_policy_bank_from_5row_csv(
            str(INPUT / key / "03_reference/candidates.csv"), str(INPUT / key / "config.json"), n_agents=5)
        simulators[key] = NashProfileSimulator(bank, config, mapping_base_path="data/input")
    return simulators[key]


def welfare(sim, key):
    """Welfare of the five regions in the last simulation, with the definition of experiment key."""
    return MomaOptions.from_config(CONFIGS[key]).regional_welfare(
        sim.model.welfare_function, sim.macro_cpc_hist, macro_region_names=sim.macro_region_names,
        model=sim.model, region_to_macro=sim.region_to_macro)


def simulate(task):
    key, actions = task
    sim = simulator(key)
    objectives, data = sim.simulate(list(actions))
    total = lambda x: aggregate_by_macro_region(x[:, YEARS], sim.region_to_macro)
    gross = total(sim.model.economy.get_gross_output())
    row = {f"a{i}": a for i, a in enumerate(actions)}
    row["fraction_above_threshold"] = objectives[5]
    row["median_warming_2100"] = float(np.median(data["global_temperature"][85]))
    for name, values in [
        ("abatement", (100 * total(data["abatement_cost"]) / gross).mean((1, 2))),  # % of output
        ("damage", (100 * total(data["economic_damage"]) / gross).mean((1, 2))),
        ("emissions", total(data["emissions"]).sum(1).mean(1)),  # billion tonnes CO2
    ]:
        row.update({f"{name}_{i}": v for i, v in enumerate(values)})
    for other in DEFINITIONS:
        row.update({f"{other}|welfare_{i}": v for i, v in enumerate(welfare(sim, other))})
    return row


if __name__ == "__main__":
    out = INPUT / "welfare_definitions"
    with Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 2) as pool:
        for key in SETS:
            rows = pool.map(simulate, [(key, c) for c in COMBINATIONS], chunksize=25)
            pd.DataFrame(rows).to_csv(out / f"{key}.csv.gz", index=False)
            print(key, "done", flush=True)
