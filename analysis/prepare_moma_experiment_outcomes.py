"""Simulate the uniform and lowest-share outcomes of all seven experiments once.

The two outcomes are profiles 0 and 1 of each experiment's focal_profiles.json. One run per
outcome and climate member gives everything the comparison figures need: temperature,
emissions, abatement spending, damages, gross output and the inputs of the decile split.
Writes outcome_<name>_1001.npz and outcome_<name>_deciles_1001.npz.
"""

import argparse
import json
from multiprocessing import get_context
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from prepare_moma_pathways import ACTION_COLUMNS, ALL_EXPERIMENTS, REGION_CODES


OUTCOMES = {"uniform": 0, "lowest_share": 1}


def simulate_batch(task):
    """Run one batch of climate members in a fresh process because JUSTICE retains model state."""
    model_root, run, actions, members = task
    sys.path.insert(0, str(model_root))
    os.chdir(model_root)

    from justice.util.pareto_nash_simulate import NashProfileSimulator, build_policy_bank_from_5row_csv
    from justice.util.regional_configuration import aggregate_by_macro_region
    from justice.welfare.decile_welfare import DecileSettings, model_weights

    bank, config = build_policy_bank_from_5row_csv(
        str(run / "03_reference/candidates.csv"), str(run / "config.json"), n_agents=len(REGION_CODES),
    )
    config["climate_ensemble_members"] = members.tolist()
    sim = NashProfileSimulator(bank, config, mapping_base_path="data/input")
    np.testing.assert_array_equal(sim.macro_region_names, REGION_CODES)
    years = np.asarray(sim.time_horizon.model_time_horizon)
    all_years = years >= 2025
    to_2100 = all_years & (years <= 2100)
    population = sim.model.economy.population_array[:, all_years]
    settings = DecileSettings(damage_income_elasticity=0.55, damage_gain_income_elasticity=1.0)

    results = []
    for profile in actions:
        _, data = sim.simulate(profile)
        out = {
            "temperature": np.asarray(data["global_temperature"])[to_2100].astype("float32"),
            "emissions": aggregate_by_macro_region(
                data["emissions"][:, to_2100], sim.region_to_macro).astype("float32"),
        }
        for name, key in (("abatement", "abatement_cost"), ("damages", "economic_damage"),
                          ("gross_output", "gross_economic_output")):
            regional = aggregate_by_macro_region(data[key][:, all_years, :], sim.region_to_macro)
            out[name] = regional.astype("float64").sum(axis=-1)
            members_2100 = aggregate_by_macro_region(data[key][:, to_2100, :], sim.region_to_macro)
            out[name + "_by_member_2100"] = members_2100.astype("float64").sum(axis=1)

        weights = model_weights(sim.model, settings)
        kept = (data["consumption"][:, all_years]
                / data["net_economic_output"][:, all_years]).astype("float64")
        damage = data["economic_damage"][:, all_years]
        out["decile_gross"] = (data["gross_economic_output"][:, all_years] * kept).sum(axis=-1)
        out["decile_damage"] = (np.maximum(damage, 0.0) * kept).sum(axis=-1)
        out["decile_gain"] = (np.maximum(-damage, 0.0) * kept).sum(axis=-1)
        out["decile_abatement"] = (data["abatement_cost"][:, all_years] * kept).sum(axis=-1)
        static = {name: getattr(weights, attribute)[:, all_years] for name, attribute in (
            ("weights_shares", "shares"), ("weights_damage", "damage"),
            ("weights_gain", "gain"), ("weights_abatement", "abatement"))}
        static.update(region_to_macro=np.asarray(sim.region_to_macro), population=population,
                      years=years[all_years])
        results.append((out, static))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path(__file__).resolve().parents[1] / "data/moma_paper/input")
    parser.add_argument("--output-dir", type=Path, default=Path("data/moma_paper/generated"))
    args = parser.parse_args()
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    data_dir, output_dir = args.data_dir.resolve(), args.output_dir.resolve()
    members = np.arange(1, 1002)
    batches = np.array_split(members, 8)

    collected = {outcome: [] for outcome in OUTCOMES}
    letters = {outcome: [] for outcome in OUTCOMES}
    with get_context("spawn").Pool(2, maxtasksperchild=1) as pool:
        for experiment in ALL_EXPERIMENTS:
            run = data_dir / experiment
            focal = json.loads((run / "04_game/focal_profiles.json").read_text())["profiles"]
            actions = [tuple(focal[index]["actions"]) for index in OUTCOMES.values()]
            results = pool.map(simulate_batch, [(Path(__file__).resolve().parents[1], run, actions, batch)
                                                for batch in batches], chunksize=1)
            expected = pd.read_csv(run / "05_reeval/payoff_table_1001.csv").set_index(ACTION_COLUMNS)
            for k, outcome in enumerate(OUTCOMES):
                parts = [result[k][0] for result in results]
                joined = {name: np.concatenate([part[name] for part in parts], axis=-1)
                          for name in ("temperature", "emissions", "abatement_by_member_2100",
                                       "gross_output_by_member_2100")}
                for name in ("abatement", "damages", "gross_output", "decile_gross", "decile_damage",
                             "decile_gain", "decile_abatement"):
                    joined[name] = sum(part[name] for part in parts) / len(members)
                share = (joined["temperature"][-1] > 2).mean()
                np.testing.assert_allclose(share, expected.loc[actions[k], "fraction_above_threshold"],
                                           rtol=0, atol=1e-10, err_msg=f"{experiment} {outcome}")
                collected[outcome].append(joined)
                letters[outcome].append("".join("ABCDE"[action] for action in actions[k]))
                print(f"finished {experiment} {outcome} {letters[outcome][-1]}: "
                      f"{100 * share:.1f}% above 2 °C", flush=True)
            static = results[0][0][1]

    output_dir.mkdir(parents=True, exist_ok=True)
    for outcome, values in collected.items():
        stacked = {name: np.stack([value[name] for value in values]) for name in values[0]}
        common = {"experiments": ALL_EXPERIMENTS, "profiles": letters[outcome], "regions": REGION_CODES,
                  "members": members}
        np.savez_compressed(
            output_dir / f"outcome_{outcome}_1001.npz", **common, years=static["years"],
            **{name: value for name, value in stacked.items() if not name.startswith("decile_")},
        )
        np.savez_compressed(
            output_dir / f"outcome_{outcome}_deciles_1001.npz", **common, **static,
            **{name.removeprefix("decile_"): value for name, value in stacked.items()
               if name.startswith("decile_")},
        )
    print("saved", flush=True)


if __name__ == "__main__":
    main()
