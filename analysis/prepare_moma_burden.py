"""Save mean regional abatement spending, damages and gross output per year for Figure 5."""

import argparse
from multiprocessing import get_context
import os
from pathlib import Path
import sys

import numpy as np

from prepare_moma_pathways import EXPERIMENTS, REGION_CODES, select_profiles


FIELDS = {"abatement": "abatement_cost", "damages": "economic_damage", "gross_output": "gross_economic_output"}


def sum_batch(task):
    """Sum one batch of climate members in a fresh process because JUSTICE retains model state."""
    model_root, run, actions, members = task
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
    window = years >= 2025

    sums = {name: [] for name in FIELDS}
    above = []
    for profile in actions:
        _, data = sim.simulate(profile)
        for name, key in FIELDS.items():
            regional = aggregate_by_macro_region(data[key][:, window, :], sim.region_to_macro)
            sums[name].append(regional.astype("float64").sum(axis=-1))
        above.append(int((data["global_temperature"][years == 2100] > 2).sum()))
    return years[window], {name: np.stack(values) for name, values in sums.items()}, np.array(above)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path(__file__).resolve().parents[1] / "data/moma_paper/input")
    parser.add_argument("--archetypes", type=Path, default=Path("config/moma_paper_archetypes.csv"))
    parser.add_argument("--output", type=Path, default=Path("data/moma_paper/generated/burden_1001.npz"))
    parser.add_argument("--processes", type=int, default=2)
    args = parser.parse_args()
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    data_dir, output = args.data_dir.resolve(), args.output.resolve()
    model_root = Path(__file__).resolve().parents[1]
    members = np.arange(1, 1002)

    profiles, totals = [], {name: [] for name in FIELDS}
    with get_context("spawn").Pool(args.processes, maxtasksperchild=1) as pool:
        for experiment in EXPERIMENTS:
            run = data_dir / experiment
            chosen = select_profiles(run, experiment, args.archetypes.resolve())
            actions = [tuple("ABCDE".index(letter) for letter in profile) for profile in chosen]
            tasks = [(model_root, run, actions, batch) for batch in np.array_split(members, 8)]
            results = []
            for index, result in enumerate(pool.imap(sum_batch, tasks), 1):
                results.append(result)
                print(f"{experiment}: finished climate batch {index}/{len(tasks)}", flush=True)
            years = results[0][0]
            for name in FIELDS:
                totals[name].append(sum(result[1][name] for result in results) / len(members))
            counts = sum(result[2] for result in results)
            for profile, count in zip(chosen, counts):
                print(f"{profile}: {count}/{len(members)} members above 2 °C in 2100", flush=True)
            profiles.extend(chosen)

    means = {name: np.concatenate(values) for name, values in totals.items()}
    assert means["abatement"].shape == (len(profiles), len(REGION_CODES), len(years))
    assert all(np.isfinite(values).all() and (values >= 0).all() for values in means.values())
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output, years=years, regions=REGION_CODES, profiles=profiles, members=members,
        model_commit=(data_dir / "COMMIT").read_text().strip(), **means,
    )
    print(f"Saved {output}", flush=True)


if __name__ == "__main__":
    main()
