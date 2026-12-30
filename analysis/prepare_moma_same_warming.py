"""Save regional abatement spending and gross output for the two same-warming policies (Figure 6)."""

import argparse
import json
from multiprocessing import get_context
import os
from pathlib import Path
import sys

import numpy as np


PROFILES = ("AEDBB", "BBEAA")
REGION_CODES = ("R5ASIA", "R5LAM", "R5MAF", "R5OECD", "R5REF")
FIELDS = {"abatement": "abatement_cost", "gross": "gross_economic_output"}


def simulate_batch(task):
    """Run both policies on one batch of climate members in a fresh process."""
    model_root, run, members = task
    sys.path.insert(0, str(model_root))
    os.chdir(model_root)

    from justice.util.pareto_nash_simulate import NashProfileSimulator, build_policy_bank_from_5row_csv
    from justice.util.regional_configuration import aggregate_by_macro_region

    bank, config = build_policy_bank_from_5row_csv(
        str(run / "03_reference/candidates.csv"), str(run / "config.json"), n_agents=len(REGION_CODES),
    )
    config["climate_ensemble_members"] = members.tolist()
    sim = NashProfileSimulator(bank, config, mapping_base_path="data/input")
    np.testing.assert_array_equal(sim.macro_region_names, REGION_CODES)
    years = np.asarray(sim.time_horizon.model_time_horizon)
    window = (years >= 2025) & (years <= 2100)

    values = {name: [] for name in (*FIELDS, "temperature")}
    for profile in PROFILES:
        _, data = sim.simulate(tuple("ABCDE".index(letter) for letter in profile))
        for name, key in FIELDS.items():
            regional = aggregate_by_macro_region(data[key][:, window, :], sim.region_to_macro)
            values[name].append(regional.astype("float64"))
        values["temperature"].append(np.asarray(data["global_temperature"])[years == 2100][0])
    return years[window], {name: np.stack(value) for name, value in values.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path(__file__).resolve().parents[1] / "data/moma_paper/input")
    parser.add_argument("--output", type=Path, default=Path("data/moma_paper/generated/same_warming_1001.npz"))
    parser.add_argument("--processes", type=int, default=2)
    args = parser.parse_args()
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    data_dir, output = args.data_dir.resolve(), args.output.resolve()
    run, model_root = data_dir / "baseline", Path(__file__).resolve().parents[1]
    members = np.arange(1, 1002)

    tasks = [(model_root, run, batch) for batch in np.array_split(members, 8)]
    results = []
    with get_context("spawn").Pool(args.processes, maxtasksperchild=1) as pool:
        for index, result in enumerate(pool.imap(simulate_batch, tasks), 1):
            results.append(result)
            print(f"finished climate batch {index}/{len(tasks)}", flush=True)
    stacked = {name: np.concatenate([result[1][name] for result in results], axis=-1)
               for name in results[0][1]}
    game = json.loads((run / "config.json").read_text())["climate_ensemble_members"]
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output, profiles=PROFILES, regions=REGION_CODES, years=results[0][0], members=members,
        game_members=np.asarray(game), **stacked,
    )
    print(f"Saved {output}", flush=True)


if __name__ == "__main__":
    main()
