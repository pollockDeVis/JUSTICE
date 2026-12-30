"""Save annual temperature and emissions for the main figures."""

import argparse
from multiprocessing import get_context
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd


REGION_CODES = ("R5ASIA", "R5LAM", "R5MAF", "R5OECD", "R5REF")
ACTION_COLUMNS = [f"a{i}" for i in range(len(REGION_CODES))]
WELFARE_COLUMNS = [f"welfare_{i}" for i in range(len(REGION_CODES))]
RISK_COLUMN = "fraction_above_threshold"
EXPERIMENTS = ("baseline", "income_groups", "zero_discounting_all")
# All seven can be prepared one at a time; EXPERIMENTS is what the main-text figures load together.
ALL_EXPERIMENTS = EXPERIMENTS + (
    "survey_discounting", "demographic_discounting", "zero_discounting_developing",
    "income_groups_regional_discounting",
)
ECONOMIC_FLOWS = ("abatement_cost", "economic_damage", "consumption")
MONETARY_FIELDS = ("abatement_spending", "climate_damages", "consumption")
IMPACT_UNITS = "2005 USD PPP per person per year"


def welfare_only_profiles(payoff):
    """Find profiles with no strictly welfare-improving unilateral switch."""
    best_response = pd.Series(True, index=payoff.index)
    for action, welfare in zip(ACTION_COLUMNS, WELFARE_COLUMNS):
        others = [column for column in ACTION_COLUMNS if column != action]
        best = payoff.groupby(level=others)[welfare].transform("max")
        best_response &= payoff[welfare].eq(best)
    return payoff.index[best_response]


def select_profiles(run, experiment, selection):
    """Keep the original candidate game when selecting policies for reevaluation."""
    payoff = pd.read_csv(run / "04_game/payoff_table.csv").set_index(ACTION_COLUMNS)
    assert len(payoff) == 5 ** len(ACTION_COLUMNS) and payoff.index.is_unique
    if experiment == "baseline":
        profiles = pd.read_csv(selection)["Policy"].tolist()
        assert len(profiles) == len(set(profiles)) == 3
        return profiles

    benchmark = welfare_only_profiles(payoff)
    assert len(benchmark) == 1, f"{experiment} must have one welfare-only equilibrium"
    stable = pd.read_csv(run / "04_game/pareto_nash.csv").set_index(ACTION_COLUMNS)
    retained = stable.loc[stable["is_undominated_equilibrium"]]
    assert benchmark[0] in retained.index
    assert np.isclose(payoff.loc[benchmark[0], RISK_COLUMN], retained[RISK_COLUMN].max())
    return ["".join("ABCDE"[action] for action in benchmark[0])]


def evaluate_batch(task):
    """Evaluate one batch in a fresh process because JUSTICE retains model state."""
    model_root, run, actions, members, include_reference = task
    sys.path.insert(0, str(model_root))
    os.chdir(model_root)

    from justice.util.pareto_nash_simulate import (
        NashProfileSimulator,
        build_policy_bank_from_5row_csv,
        model_outputs,
    )
    from justice.util.regional_configuration import aggregate_by_macro_region

    bank, config = build_policy_bank_from_5row_csv(
        str(run / "03_reference/candidates.csv"), str(run / "config.json"), n_agents=len(REGION_CODES),
    )
    config["climate_ensemble_members"] = members.tolist()
    sim = NashProfileSimulator(bank, config, mapping_base_path="data/input")
    np.testing.assert_array_equal(sim.macro_region_names, REGION_CODES)
    assert len(members) == sim.no_of_ensembles
    years = np.asarray(sim.time_horizon.model_time_horizon)
    window = (years >= 2025) & (years <= 2100)
    np.testing.assert_array_equal(years[window], np.arange(2025, 2101))

    temperatures, emissions, objectives = [], [], []
    economic_amounts = []
    population = aggregate_by_macro_region(sim.region_population[:, window, :], sim.region_to_macro)
    assert np.isfinite(population).all() and (population > 0).all()

    def period_means_per_person(data):
        """Divide regional flows by regional population, then average the annual amounts."""
        totals = [aggregate_by_macro_region(data[key][:, window, :], sim.region_to_macro)
                  for key in ECONOMIC_FLOWS]
        # Trillion 2005 USD PPP per year divided by million people.
        return (1e6 * np.stack(totals) / population).mean(axis=2)

    for profile in actions:
        objective, data = sim.simulate(profile)
        objectives.append(objective)
        temperatures.append(data["global_temperature"][window].copy())
        emissions.append(aggregate_by_macro_region(data["emissions"][:, window], sim.region_to_macro))
        economic_amounts.append(period_means_per_person(data))

    reference, reference_consumption = None, None
    if include_reference:
        sim.moma_options.reset_model(sim.model)
        zero_controls = np.zeros((sim.n_regions, sim.no_of_ensembles))
        for timestep in range(sim.n_timesteps):
            sim.model.stepwise_run(
                emission_control_rate=zero_controls, timestep=timestep, endogenous_savings_rate=True,
            )
        reference_data = model_outputs(sim.model)
        reference = aggregate_by_macro_region(reference_data["emissions"][:, window], sim.region_to_macro)
        reference_impacts = period_means_per_person(reference_data)
        np.testing.assert_allclose(reference_impacts[0], 0, rtol=0, atol=1e-10)
        reference_consumption = reference_impacts[2]
    return (np.stack(temperatures), np.stack(emissions), reference, np.asarray(objectives),
            np.stack(economic_amounts), reference_consumption)


def prepare_pathways(data_dir, selection, output, experiment, ensemble_size):
    """Combine the member-level outputs and verify them against archived evaluations."""
    run = data_dir / experiment
    model_root = Path(__file__).resolve().parents[1]
    model_commit = (data_dir / "COMMIT").read_text().strip()
    profiles = select_profiles(run, experiment, selection)
    actions = [tuple("ABCDE".index(letter) for letter in profile) for profile in profiles]
    include_reference = experiment == "baseline"
    config_path = run / "config.json"

    if ensemble_size == 1001:
        members = np.arange(1, 1002)
        tasks = [(model_root, run, actions, batch, include_reference)
                 for batch in np.array_split(members, 8)]
        results = []
        with get_context("spawn").Pool(2, maxtasksperchild=1) as pool:
            for index, result in enumerate(pool.imap(evaluate_batch, tasks), 1):
                results.append(result)
                print(f"{experiment}: finished climate batch {index}/{len(tasks)}", flush=True)
        temperature = np.concatenate([result[0] for result in results], axis=-1)
        emissions = np.concatenate([result[1] for result in results], axis=-1)
        reference = np.concatenate([result[2] for result in results], axis=-1) if include_reference else None
        amounts = np.concatenate([result[4] for result in results], axis=-1)
        reference_consumption = (
            np.concatenate([result[5] for result in results], axis=-1) if include_reference else None
        )
        payoff = pd.read_csv(run / "05_reeval/payoff_table_1001.csv").set_index(ACTION_COLUMNS)
    else:
        import json

        config = json.loads(config_path.read_text())
        members = np.asarray(config["climate_ensemble_members"], dtype=int)
        temperature, emissions, reference, objectives, amounts, reference_consumption = evaluate_batch(
            (model_root, run, actions, members, include_reference),
        )
        payoff = pd.read_csv(run / "04_game/payoff_table.csv").set_index(ACTION_COLUMNS)
        np.testing.assert_allclose(
            objectives, payoff.loc[actions, WELFARE_COLUMNS + [RISK_COLUMN]], rtol=0, atol=1e-6,
        )
        summaries = pd.read_csv(data_dir / f"welfare_definitions/{experiment}.csv.gz").set_index(ACTION_COLUMNS)
        np.testing.assert_allclose(np.median(temperature[:, -1], axis=-1),
                                   summaries.loc[actions, "median_warming_2100"], rtol=0, atol=1e-6)
        np.testing.assert_allclose(emissions.sum(axis=2).mean(axis=-1),
                                   summaries.loc[actions, [f"emissions_{i}" for i in range(len(REGION_CODES))]],
                                   rtol=1e-7, atol=1e-6)

    assert len(members) == len(np.unique(members)) == temperature.shape[-1] == ensemble_size
    counts = np.count_nonzero(temperature[:, -1] > 2, axis=-1)
    np.testing.assert_allclose(counts / ensemble_size, payoff.loc[actions, RISK_COLUMN],
                               rtol=0, atol=1e-10, err_msg=experiment)
    for profile, median, count in zip(profiles, np.median(temperature[:, -1], axis=-1), counts):
        print(f"{profile}: {median:.2f} °C in 2100, {count}/{ensemble_size} above 2 °C", flush=True)

    output.parent.mkdir(parents=True, exist_ok=True)
    assert amounts.shape == (len(profiles), len(MONETARY_FIELDS), len(REGION_CODES), ensemble_size)
    assert np.isfinite(amounts).all() and (amounts[:, 0] >= 0).all()
    reference_data = {}
    if include_reference:
        assert reference_consumption.shape == (len(REGION_CODES), ensemble_size)
        assert np.isfinite(reference_consumption).all() and (reference_consumption > 0).all()
        reference_data = {
            "no_mitigation_emissions": reference,
            "no_mitigation_consumption_per_person": reference_consumption,
        }
    with TemporaryDirectory(dir=output.parent) as temporary:
        staged = Path(temporary) / output.name
        np.savez_compressed(
            staged, years=np.arange(2025, 2101), members=members, regions=REGION_CODES,
            profiles=profiles, temperature=temperature, emissions=emissions,
            experiment=experiment, model_commit=model_commit, monetary_amounts_per_person=amounts,
            monetary_fields=MONETARY_FIELDS, monetary_units=IMPACT_UNITS, **reference_data,
        )
        staged.replace(output)
    print(f"Saved {output}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path(__file__).resolve().parents[1] / "data/moma_paper/input")
    parser.add_argument("--archetypes", type=Path, default=Path("config/moma_paper_archetypes.csv"))
    parser.add_argument("--experiment", choices=ALL_EXPERIMENTS, default="baseline")
    parser.add_argument("--ensemble-size", choices=(50, 1001), type=int, default=1001)
    parser.add_argument("--output", type=Path)
    if "OMP_NUM_THREADS" not in os.environ:
        os.environ["OMP_NUM_THREADS"] = "1"
    if "OPENBLAS_NUM_THREADS" not in os.environ:
        os.environ["OPENBLAS_NUM_THREADS"] = "1"
    args = parser.parse_args()
    default_name = f"pathways_{args.experiment}_{args.ensemble_size}.npz"
    output = args.output or Path("data/moma_paper/generated") / default_name
    prepare_pathways(args.data_dir.resolve(), args.archetypes.resolve(), output.resolve(), args.experiment,
                     args.ensemble_size)


if __name__ == "__main__":
    main()
