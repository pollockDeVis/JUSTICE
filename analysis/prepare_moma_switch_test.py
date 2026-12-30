"""Test whether any region gains by leaving one of the three baseline policies (supplementary figure).

Each region switches in turn to its four other candidate policies while the other regions keep
theirs. The welfare of the switching region is computed under the baseline, intragenerational
equity and intergenerational equity definitions, on all 1,001 climate members.
"""

import argparse
from multiprocessing import get_context
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd


POLICIES = {"Fair and ambitious": "DDDBB", "Reversed burden": "BBEAA", "Welfare-focused": "CAAAA"}
REGIONS = ("Asia", "Latin America", "Middle East & Africa", "OECD & EU", "Reforming Economies")
LETTERS = "ABCDE"
ELASTICITY = 1.45
FLOOR = 0.22828  # thousand US dollars per person and year
# name: (time preference, prioritarian in Asia, Latin America, Middle East and Africa)
DEFINITIONS = {"baseline": (0.015, False), "income_groups": (0.015, True),
               "zero_discounting_all": (0.0, False)}


def combinations():
    """The three policies and every policy one region away from them."""
    found = set(POLICIES.values())
    for policy in POLICIES.values():
        found |= {policy[:r] + letter + policy[r + 1:] for r in range(5) for letter in LETTERS}
    return sorted(found)


def simulate_batch(task):
    """Run every combination on one batch of climate members in a fresh process."""
    model_root, run, members = task
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(model_root))
    os.chdir(model_root)

    from justice.util.pareto_nash_simulate import NashProfileSimulator, build_policy_bank_from_5row_csv

    bank, config = build_policy_bank_from_5row_csv(
        str(run / "03_reference/candidates.csv"), str(run / "config.json"), n_agents=len(REGIONS),
    )
    config["climate_ensemble_members"] = members.tolist()
    sim = NashProfileSimulator(bank, config, mapping_base_path="data/input")

    out = {}
    for letters in combinations():
        _, data = sim.simulate([LETTERS.index(letter) for letter in letters])
        model = sim.model.data
        temperature = data["global_temperature"]
        assert temperature.shape[-1] == len(members)
        region_to_macro = np.array(sim.region_to_macro)
        population = np.array(sim.region_population)
        if population.ndim == 2:
            population = population[:, :, None]
        consumption = np.array(model["consumption"])
        per_output = consumption / model["net_economic_output"]
        damage = model["economic_damage"]
        # sums over members, divided by the member count once all batches are in
        out[letters] = {
            "macro": np.stack([
                (1e3 * consumption[region_to_macro == m].sum(0)
                 / population[region_to_macro == m].sum(0)).sum(-1) for m in range(5)]),
            "gross": (model["gross_economic_output"] * per_output).sum(-1),
            "damage": (np.maximum(damage, 0) * per_output).sum(-1),
            "benefit": (np.maximum(-damage, 0) * per_output).sum(-1),
            "abatement": (model["abatement_cost"] * per_output).sum(-1),
            "warm": int((np.array(temperature[85]) > 2.0).sum()),  # year 2100
        }
    economy = sim.model.economy
    population = np.array(economy.population_array, float)
    gdp = np.array(economy.gdp_array, float)
    inputs = {
        "population": population[:, :, 0] if population.ndim == 3 else population,
        "gdp": gdp[:, :, 0] if gdp.ndim == 3 else gdp,
        "region_to_macro": np.array(sim.region_to_macro),
        "names": [str(name).lower() for name in economy.region_list],
        "years": np.array(economy.model_time_horizon, float),
    }
    return out, inputs


def decile_shares(path, names, years):
    """Income share of each decile (region, year, decile) from the SSP2 table."""
    table = pd.read_csv(path)
    table["region"] = table.region.str.strip().str.lower()
    shares = np.empty((len(names), len(years), 10))
    for i, name in enumerate(names):
        region = table[table.region == name].pivot(index="year", columns="decile", values="share").sort_index()
        for d in range(10):
            shares[i, :, d] = np.interp(years, region.index.values, region.values[:, d])
    return shares / shares.sum(-1, keepdims=True)


def welfare_and_share(sums, inputs, shares, n_members):
    """Welfare per definition and macro-region, and the fraction of members above 2 °C in 2100."""
    population, gdp = inputs["population"], inputs["gdp"]
    region_to_macro, years = inputs["region_to_macro"], inputs["years"]

    def weights(elasticity):
        raw = shares ** (elasticity[..., None] if np.ndim(elasticity) else elasticity)
        return raw / raw.sum(-1, keepdims=True)

    damage_weights, benefit_weights = weights(0.55), weights(1.0)
    abatement_weights = weights(3.3219 - 0.2334 * np.log(1e6 * gdp / population))

    result, floored = {}, 0
    for letters, total in sums.items():
        mean = {key: value / n_members for key, value in total.items()}
        groups = 1e3 * (
            mean["gross"][..., None] * shares - mean["damage"][..., None] * damage_weights
            + mean["benefit"][..., None] * benefit_weights - mean["abatement"][..., None] * abatement_weights
        ) / (0.1 * population[..., None])
        floored += int((groups[region_to_macro < 3] < FLOOR).sum())
        groups = np.maximum(groups, FLOOR)
        prioritarian = mean["macro"].copy()
        for m in range(3):
            inside = region_to_macro == m
            group_share = 0.1 * population[inside] / population[inside].sum(0)
            prioritarian[m] = 1.0 / (group_share[..., None] / groups[inside]).sum(axis=(0, 2))
        welfare = {}
        for name, (rate, use_groups) in DEFINITIONS.items():
            consumption = prioritarian if use_groups else mean["macro"]
            discount = 1.0 / (1 + rate) ** (years - 2015)
            utility = consumption ** (1 - ELASTICITY) / (1 - ELASTICITY) - 1
            welfare[name] = (utility * discount).sum(-1)
        result[letters] = {"welfare": welfare, "share": mean["warm"]}
    return result, floored


def switch_table(result, years):
    """One row per definition, policy, region and alternative candidate."""
    rows = []
    for definition, (rate, _) in DEFINITIONS.items():
        weight_sum = (1.0 / (1 + rate) ** (years - 2015)).sum()
        for policy, letters in POLICIES.items():
            for r, region in enumerate(REGIONS):
                for candidate in LETTERS.replace(letters[r], ""):
                    after = result[letters[:r] + candidate + letters[r + 1:]]
                    before = result[letters]
                    new, old = after["welfare"][definition][r], before["welfare"][definition][r]
                    change = ((new + weight_sum) / (old + weight_sum)) ** (-1 / (ELASTICITY - 1)) - 1
                    share = after["share"] - before["share"]
                    rows.append({
                        "definition": definition, "policy": policy, "region": region,
                        "from_candidate": letters[r], "candidate": candidate,
                        "welfare_change_pct": 100 * change,
                        "share_before_pct": 100 * before["share"], "share_change_points": 100 * share,
                        "switches": bool(new >= old and share <= 0 and (new > old or share < 0)),
                    })
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path(__file__).resolve().parents[1] / "data/moma_paper/input")
    parser.add_argument("--output", type=Path, default=Path("data/moma_paper/generated/switch_test_1001.csv"))
    parser.add_argument("--processes", type=int, default=2)
    args = parser.parse_args()
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    data_dir, output = args.data_dir.resolve(), args.output.resolve()
    run, model_root = data_dir / "baseline", Path(__file__).resolve().parents[1]
    members = np.arange(1, 1002)

    tasks = [(model_root, run, batch) for batch in np.array_split(members, 11)]
    sums, inputs = None, None
    with get_context("spawn").Pool(args.processes, maxtasksperchild=1) as pool:
        for index, (batch, inputs) in enumerate(pool.imap(simulate_batch, tasks), 1):
            if sums is None:
                sums = batch
            else:
                sums = {key: {name: sums[key][name] + batch[key][name] for name in sums[key]} for key in sums}
            print(f"finished climate batch {index}/{len(tasks)}", flush=True)

    shares = decile_shares(model_root / "data/input/decile_shares_ssp2_ed57.csv", inputs["names"], inputs["years"])
    result, floored = welfare_and_share(sums, inputs, shares, len(members))
    table = switch_table(result, inputs["years"])
    output.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(output, index=False)
    print(f"Saved {output}, {int(table.switches.sum())} of {len(table)} switches, {floored} decile-years at the floor")


if __name__ == "__main__":
    main()
