"""Save decile consumption inputs and Theil-L inequality for the MOMA decile figures.

The decile split is applied after each run, with the damage, gain and abatement rules of
justice/welfare/decile_welfare.py. The index is computed for every climate member from the
consumption of 57 model regions x 10 deciles, then averaged over members.
"""

import argparse
import importlib.util
from multiprocessing import get_context
import os
from pathlib import Path
import sys

import numpy as np

from prepare_moma_pathways import EXPERIMENTS, REGION_CODES, select_profiles


INEQUALITY_MODULE = Path(__file__).resolve().parents[1] / "justice/util/moma_inequality.py"
FIELDS = ("gross", "damage", "gain", "abatement")
# Which of (damages, abatement) are taken out of consumption in each case
CASES = {"both": (1, 1), "damages_only": (1, 0), "abatement_only": (0, 1), "neither": (0, 0)}


def load_inequality():
    spec = importlib.util.spec_from_file_location("moma_inequality", INEQUALITY_MODULE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def sum_batch(task):
    """Sum one batch of climate members in a fresh process because JUSTICE retains model state."""
    model_root, run, actions, members = task
    theil = load_inequality().theil_l_components
    sys.path.insert(0, str(model_root))
    os.chdir(model_root)

    from justice.util.pareto_nash_simulate import NashProfileSimulator, build_policy_bank_from_5row_csv
    from justice.welfare.decile_welfare import DecileSettings, model_weights

    bank, config = build_policy_bank_from_5row_csv(
        str(run / "03_reference/candidates.csv"), str(run / "config.json"), n_agents=len(REGION_CODES),
    )
    config["climate_ensemble_members"] = members.tolist()
    sim = NashProfileSimulator(bank, config, mapping_base_path="data/input")
    np.testing.assert_array_equal(sim.macro_region_names, REGION_CODES)
    years = np.asarray(sim.time_horizon.model_time_horizon)
    window = years >= 2025
    population = sim.model.economy.population_array[:, window]
    settings = DecileSettings(damage_income_elasticity=0.55, damage_gain_income_elasticity=1.0)

    sums = {name: [] for name in FIELDS}
    indices = []
    lowest = np.inf
    for profile in actions:
        _, data = sim.simulate(profile)
        weights = model_weights(sim.model, settings)
        q, w_dam, w_gain, w_abat = (
            getattr(weights, name)[:, window] for name in ("shares", "damage", "gain", "abatement")
        )
        kept = (data["consumption"][:, window] / data["net_economic_output"][:, window]).astype("float64")
        damage = data["economic_damage"][:, window]
        parts = {
            "gross": data["gross_economic_output"][:, window] * kept,
            "damage": np.maximum(damage, 0.0) * kept,
            "gain": np.maximum(-damage, 0.0) * kept,
            "abatement": data["abatement_cost"][:, window] * kept,
        }
        for name in FIELDS:
            sums[name].append(parts[name].sum(axis=-1))

        # index[case, between or within, year], summed over members
        index = np.zeros((len(CASES), 2, window.sum()))
        for t in range(window.sum()):
            split = {name: parts[name][:, t][:, None, :] for name in FIELDS}
            income = split["gross"] * q[:, t, :, None]
            lost = split["damage"] * w_dam[:, t, :, None] - split["gain"] * w_gain[:, t, :, None]
            spent = split["abatement"] * w_abat[:, t, :, None]
            per_person = 1e3 / (0.1 * population[:, t])[:, None, None]
            for c, (with_damage, with_abatement) in enumerate(CASES.values()):
                consumption = (income - with_damage * lost - with_abatement * spent) * per_person
                lowest = min(lowest, consumption.min())
                between, within = theil(consumption, population[:, t])
                index[c, 0, t], index[c, 1, t] = between.sum(), within.sum()
        indices.append(index)

    static = {
        "weights_shares": q, "weights_damage": w_dam, "weights_gain": w_gain,
        "weights_abatement": w_abat, "region_to_macro": np.asarray(sim.region_to_macro),
        "population": population, "years": years[window],
    }
    return {name: np.stack(values) for name, values in sums.items()}, np.stack(indices), lowest, static


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path(__file__).resolve().parents[1] / "data/moma_paper/input")
    parser.add_argument("--archetypes", type=Path, default=Path("config/moma_paper_archetypes.csv"))
    parser.add_argument("--output", type=Path, default=Path("data/moma_paper/generated/deciles_1001.npz"))
    parser.add_argument("--processes", type=int, default=2)
    args = parser.parse_args()
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    data_dir, output = args.data_dir.resolve(), args.output.resolve()
    model_root = Path(__file__).resolve().parents[1]
    members = np.arange(1, 1002)

    profiles, totals, indices, lowest = [], {name: [] for name in FIELDS}, [], np.inf
    with get_context("spawn").Pool(args.processes, maxtasksperchild=1) as pool:
        for experiment in EXPERIMENTS:
            run = data_dir / experiment
            chosen = select_profiles(run, experiment, args.archetypes.resolve())
            actions = [tuple("ABCDE".index(letter) for letter in profile) for profile in chosen]
            tasks = [(model_root, run, actions, batch) for batch in np.array_split(members, 8)]
            results = []
            for number, result in enumerate(pool.imap(sum_batch, tasks), 1):
                results.append(result)
                print(f"{experiment}: finished climate batch {number}/{len(tasks)}", flush=True)
            for name in FIELDS:
                totals[name].append(sum(result[0][name] for result in results) / len(members))
            indices.append(sum(result[1] for result in results) / len(members))
            lowest = min(lowest, *(result[2] for result in results))
            static = results[0][3]
            profiles.extend(chosen)

    means = {name: np.concatenate(values) for name, values in totals.items()}
    theil = np.concatenate(indices)
    assert lowest > 0 and np.isfinite(theil).all(), f"lowest decile consumption {lowest}"
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output, profiles=profiles, members=members, regions=REGION_CODES,
        theil=theil, theil_cases=list(CASES), lowest_consumption=lowest,
        model_commit=(data_dir / "COMMIT").read_text().strip(), **static, **means,
    )
    print(f"Lowest decile consumption: {lowest:.4f} thousand USD per person")
    print(f"Saved {output}", flush=True)


if __name__ == "__main__":
    main()
