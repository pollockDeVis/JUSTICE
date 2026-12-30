"""One region switches alone, and all regions switch at once, for three outcomes of all seven experiments.

The single-region searches of each run (06_single/*/final_archive.csv) give policies for one region
while the other four keep theirs. A policy is better if it is at least as good in the region's own
welfare and in the share of climate members above 2 °C in 2100, and better in one of them by more
than the joint run's epsilon. It must still pass when simulated again on the 50 members of the game.
Each region takes its better policy with the most welfare. On 1,001 members we then simulate
(a) no region switching, (b) each of these regions switching alone and (c) all of them switching.
Welfare is computed from the batch sums with the model's own formulas and checked against
05_reeval/payoff_table_1001.csv for every starting outcome. The same three cases are also kept
for the 50 members of the game (columns ending in _50), where the regions choose.
Batch results for 1,001 members already in --cache are used again if the profiles are the same.

Writes data/moma_paper/single_region_outcomes.csv (one row per experiment, outcome and region).
"""

import argparse
import json
from multiprocessing import get_context
import os
from pathlib import Path
import pickle
import sys

import numpy as np
import pandas as pd

from prepare_moma_pathways import ACTION_COLUMNS, ALL_EXPERIMENTS, REGION_CODES


OUTCOMES = {"uniform": 0, "lowest_share": 1, "welfare_focused": 2}
SHARE = "fraction_above_threshold"
PARTS = (("center", 15), ("radii", 15), ("weights", 5))
SUMS = ("gross", "damage", "gain", "abatement")


def simulate(task):
    """Simulate several profiles for one set of climate members in a fresh process."""
    model_root, bank, config, profiles, members = task
    sys.path.insert(0, str(model_root))
    os.chdir(model_root)

    from justice.util.pareto_nash_simulate import NashProfileSimulator
    from justice.welfare.decile_welfare import model_weights

    if members is not None:
        config = {**config, "climate_ensemble_members": members}
    sim = NashProfileSimulator(bank, config, mapping_base_path="data/input")
    np.testing.assert_array_equal(sim.macro_region_names, REGION_CODES)
    results = []
    for profile in profiles:
        objectives, data = sim.simulate(profile)
        out = {"objectives": np.array(objectives, float),
               "consumption": sim.macro_cpc_hist.sum(axis=2),
               "temperature_2100": np.array(data["global_temperature"][sim.temperature_year_index])}
        if sim.moma_options.uses_deciles:
            kept = data["consumption"] / data["net_economic_output"]
            damage = data["economic_damage"]
            out["gross"] = (data["gross_economic_output"] * kept).sum(axis=-1)
            out["damage"] = (np.maximum(damage, 0.0) * kept).sum(axis=-1)
            out["gain"] = (np.maximum(-damage, 0.0) * kept).sum(axis=-1)
            out["abatement"] = (data["abatement_cost"] * kept).sum(axis=-1)
        results.append(out)

    welfare_function = sim.model.welfare_function
    rates = sim.moma_options.regional_time_preference_rates(sim.macro_region_names)
    if rates is None:
        rates = np.full(len(REGION_CODES), welfare_function.pure_rate_of_social_time_preference)
    assert welfare_function.risk_aversion == 0
    static = {"rates": np.asarray(rates, float), "timestep": sim.timestep,
              "years": np.asarray(sim.time_horizon.model_time_horizon),
              "elasticity": float(welfare_function.elasticity_of_marginal_utility_of_consumption)}
    if sim.moma_options.uses_deciles:
        settings = sim.moma_options.decile_settings()
        weights = model_weights(sim.model, settings)
        static.update(
            weights={name: getattr(weights, name) for name in ("shares", "damage", "gain", "abatement")},
            population=sim.model.economy.population_array.copy(),
            region_to_macro=np.asarray(sim.region_to_macro),
            aversion=np.array([sim.moma_options.regional_inequality_aversion[name] for name in REGION_CODES]),
            floor=settings.consumption_floor, rebalancing=settings.floor_rebalancing,
        )
    return results, static


def welfare_of(parts, static, n_members):
    """Own welfare of the five regions from the sums over climate members, and the sum of weights."""
    from justice.welfare import decile_welfare as dw

    steps = np.arange(len(static["years"]))
    discount = (1 + static["rates"])[:, None] ** -(static["timestep"] * steps)[None, :]
    consumption = sum(part["consumption"] for part in parts) / n_members
    if "weights" in static:
        mean = {name: (sum(part[name] for part in parts) / n_members)[..., None] for name in SUMS}
        weights = static["weights"]
        income = (mean["gross"] * weights["shares"] - mean["damage"] * weights["damage"]
                  + mean["gain"] * weights["gain"] - mean["abatement"] * weights["abatement"])
        deciles = dw.TO_THOUSAND_USD * income / (dw.DECILE_POPULATION_SHARE * static["population"][..., None])
        deciles = dw.apply_floor(deciles, static["floor"], static["rebalancing"])[0]
        for r in np.flatnonzero(static["aversion"] > 0):
            consumption[r] = dw.equally_distributed_equivalent(
                deciles, static["population"], static["region_to_macro"], int(r), static["aversion"][r])
    eta = static["elasticity"]
    utility = consumption ** (1 - eta) / (1 - eta)
    return ((utility - 1) * discount).sum(axis=1), discount.sum(axis=1)


def better(w, s, w0, s0, e_w, e_f):
    return (w >= w0) & (s <= s0 + 1e-12) & ((w > w0 + e_w) | (s < s0 - e_f))


def load_experiment(data_dir, runs_dir, experiment):
    """Candidate policies plus every search policy that passes the rule, and the three outcomes."""
    sys.path.insert(0, str(data_dir / "model_code"))
    from justice.util.pareto_nash_simulate import build_policy_bank_from_5row_csv

    folder = data_dir / experiment
    bank, config = build_policy_bank_from_5row_csv(
        str(folder / "03_reference/candidates.csv"), str(folder / "config.json"), n_agents=5)
    run = runs_dir / config["game"]["name"]
    focal = json.loads((run / "04_game/focal_profiles.json").read_text())["profiles"]
    assert [p["actions"] for p in focal] == [
        p["actions"] for p in json.loads((folder / "04_game/focal_profiles.json").read_text())["profiles"]]
    policies = [list(bank[i]) for i in range(5)]
    found = []  # (outcome, region, action number of the new policy, search welfare, search share)
    for outcome, p in OUTCOMES.items():
        for i, code in enumerate(REGION_CODES):
            archive = pd.read_csv(run / f"06_single/profile_{p}/agent_{i}/final_archive.csv")
            w, s = archive[f"macro_welfare_{code}"], archive[SHARE]
            passing = archive[better(w, s, focal[p]["welfare"][i], focal[p]["fraction"],
                                     config["epsilons"][i], config["epsilons"][5])]
            columns = [f"{q} {i} {j}" for q, n in PARTS for j in range(n)]
            for _, row in passing.drop_duplicates(subset=columns).iterrows():
                policies[i].append(row[columns].to_numpy(float))
                found.append((outcome, i, len(policies[i]) - 1,
                              row[f"macro_welfare_{code}"], row[SHARE]))
    size = max(map(len, policies))
    bank = np.array([p + [p[0]] * (size - len(p)) for p in policies])
    return folder, bank, config, focal, found


def switched(start, choices):
    """The profile after the regions in choices take their new policy."""
    profile = list(start)
    for region, action in choices.items():
        profile[region] = action
    return tuple(profile)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("../moma_hpc/results/notebook_data"))
    parser.add_argument("--runs-dir", type=Path, default=Path("../moma_hpc/results/runs"))
    parser.add_argument("--output", type=Path, default=Path("data/moma_paper/single_region_outcomes.csv"))
    parser.add_argument("--cache", type=Path, required=True, help="folder for the batch results")
    args = parser.parse_args()
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    data_dir, runs_dir = args.data_dir.resolve(), args.runs_dir.resolve()
    model_root = data_dir / "model_code"
    args.cache.mkdir(parents=True, exist_ok=True)
    experiments = list(ALL_EXPERIMENTS)
    loaded = {e: load_experiment(data_dir, runs_dir, e) for e in experiments}

    with get_context("spawn").Pool(2, maxtasksperchild=1) as pool:
        # Stage 1: the 50 members of the game. Simulate every passing policy again.
        tasks = []
        for e in experiments:
            _, bank, config, focal, found = loaded[e]
            starts = [tuple(focal[p]["actions"]) for p in OUTCOMES.values()]
            alone = [switched(focal[OUTCOMES[o]]["actions"], {i: a}) for o, i, a, _, _ in found]
            tasks.append((model_root, bank, config, starts + alone, None))
        first = pool.map(simulate, tasks, chunksize=1)
        print("stage 1 done", flush=True)

        choices, counts, alone50 = {}, {}, {}
        for e, (results, _) in zip(experiments, first):
            _, bank, config, focal, found = loaded[e]
            for k, (outcome, p) in enumerate(OUTCOMES.items()):
                np.testing.assert_allclose(results[k]["objectives"], focal[p]["welfare"] + [focal[p]["fraction"]],
                                           rtol=0, atol=1e-6, err_msg=f"{e} {outcome}: saved outcome")
                base = results[k]["objectives"]
                for i in range(5):
                    passing = []
                    listed = 0
                    for n, (o, region, action, _, _) in enumerate(found):
                        if (o, region) != (outcome, i):
                            continue
                        listed += 1
                        new = results[len(OUTCOMES) + n]["objectives"]
                        if better(new[i], new[5], base[i], base[5], config["epsilons"][i], config["epsilons"][5]):
                            passing.append((new[i], action, new[5]))
                    counts[e, outcome, i] = (listed, len(passing))
                    if passing:
                        best = max(passing)
                        choices.setdefault((e, outcome), {})[i] = best[1]
                        alone50[e, outcome, i] = (best[0], best[2])
        with open(args.cache / "stage1.pkl", "wb") as handle:
            pickle.dump((first, choices, counts), handle)

        # The 50 members again: all chosen regions switching together.
        tasks = []
        for e in experiments:
            _, bank, config, focal, _ = loaded[e]
            profiles = [switched(focal[p]["actions"], choices.get((e, outcome), {}))
                        for outcome, p in OUTCOMES.items()]
            tasks.append((model_root, bank, config, profiles, None))
        together = {e: results for e, (results, _) in zip(experiments, pool.map(simulate, tasks, chunksize=1))}
        start50 = {e: results for e, (results, _) in zip(experiments, first)}
        print("all-switch on 50 members done", flush=True)

        # Stage 2: 1,001 members.
        sys.path.insert(0, str(model_root))
        members = np.arange(1, 1002)
        batches = [[int(m) for m in batch] for batch in np.array_split(members, 8)]
        rows = []
        for e in experiments:
            folder, bank, config, focal, _ = loaded[e]
            profiles, keys = [], []
            for outcome, p in OUTCOMES.items():
                start = focal[p]["actions"]
                chosen = choices.get((e, outcome), {})
                profiles.append(tuple(start))
                keys.append((outcome, "none"))
                for i, action in chosen.items():
                    profiles.append(switched(start, {i: action}))
                    keys.append((outcome, i))
                profiles.append(switched(start, chosen))
                keys.append((outcome, "all"))
            cached = args.cache / f"stage2_{e}.pkl"
            results = None
            if cached.exists():
                with open(cached, "rb") as handle:
                    old_keys, old_profiles, old_results = pickle.load(handle)
                if (old_keys, old_profiles) == (keys, profiles):
                    results = old_results
            if results is None:
                results = pool.map(simulate, [(model_root, bank, config, profiles, batch) for batch in batches],
                                   chunksize=1)
                with open(cached, "wb") as handle:
                    pickle.dump((keys, profiles, results), handle)
            static = results[0][1]
            values = {}
            for k, key in enumerate(keys):
                parts = [result[0][k] for result in results]
                welfare, weights = welfare_of(parts, static, len(members))
                temperature = np.concatenate([part["temperature_2100"] for part in parts])
                assert temperature.size == len(members)
                values[key] = (welfare, float((temperature > 2).mean()), float(np.median(temperature)))
            expected = pd.read_csv(folder / "05_reeval/payoff_table_1001.csv").set_index(ACTION_COLUMNS)
            for k, (outcome, p) in enumerate(OUTCOMES.items()):
                saved = expected.loc[tuple(focal[p]["actions"])]
                welfare, share, _ = values[outcome, "none"]
                difference = np.abs(welfare - saved[[f"welfare_{i}" for i in range(5)]].to_numpy(float)).max()
                print(f"{e} {outcome}: welfare differs from the saved table by {difference:.2e}", flush=True)
                assert difference < 1e-5
                np.testing.assert_allclose(share, saved[SHARE], rtol=0, atol=1e-10)
                chosen = choices.get((e, outcome), {})
                all_welfare, all_share, all_median = values[outcome, "all"]
                before50 = start50[e][k]["objectives"]
                all50 = together[e][k]["objectives"]
                for i in range(5):
                    def change(after, before):
                        return 100 * (((after + weights[i]) / (before + weights[i]))
                                      ** (-1 / (static["elasticity"] - 1)) - 1)
                    alone = values.get((outcome, i))
                    new50 = alone50.get((e, outcome, i))
                    rows.append({
                        "experiment": e, "outcome": outcome, "region": REGION_CODES[i],
                        "policies": "".join("ABCDE"[a] for a in focal[p]["actions"]),
                        "passing_in_search": counts[e, outcome, i][0],
                        "passing_resimulated": counts[e, outcome, i][1],
                        "switches": i in chosen,
                        "welfare_no_one": welfare[i],
                        "welfare_alone": alone[0][i] if alone else np.nan,
                        "welfare_all": all_welfare[i],
                        "welfare_change_alone_percent": change(alone[0][i], welfare[i]) if alone else np.nan,
                        "welfare_change_all_percent": change(all_welfare[i], welfare[i]),
                        "welfare_change_alone_percent_50": change(new50[0], before50[i]) if new50 else np.nan,
                        "welfare_change_all_percent_50": change(all50[i], before50[i]),
                        "share_no_one_50": before50[5],
                        "share_alone_50": new50[1] if new50 else np.nan,
                        "share_all_50": all50[5],
                        "share_no_one": share,
                        "share_alone": alone[1] if alone else np.nan,
                        "share_all": all_share,
                        "median_2100_no_one": values[outcome, "none"][2],
                        "median_2100_all": all_median,
                    })
            pd.DataFrame(rows).to_csv(args.output, index=False)
            print(f"finished {e}", flush=True)
    print("saved", len(rows), "rows", flush=True)


if __name__ == "__main__":
    main()
