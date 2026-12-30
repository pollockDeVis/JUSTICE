"""Save regional abatement spending and gross output of each experiment's welfare-focused policy."""

import argparse
from multiprocessing import get_context
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from prepare_moma_pathways import ACTION_COLUMNS, ALL_EXPERIMENTS, REGION_CODES, welfare_only_profiles
from prepare_moma_same_warming import FIELDS


def welfare_focused(run):
    """The candidate indices of the welfare-only equilibrium."""
    payoff = pd.read_csv(run / "04_game/payoff_table.csv").set_index(ACTION_COLUMNS)
    benchmark = welfare_only_profiles(payoff)
    assert len(benchmark) == 1
    return tuple(int(action) for action in benchmark[0])


def simulate_batch(task):
    """Run one batch of climate members in a fresh process and sum the years 2025 to 2100.

    The process must be fresh because JUSTICE retains model state between simulators.
    """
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
    window = (years >= 2025) & (years <= 2100)
    _, data = sim.simulate(actions)
    sums = {name: aggregate_by_macro_region(data[key][:, window, :], sim.region_to_macro).sum(axis=1)
            for name, key in FIELDS.items()}
    above = np.asarray(data["global_temperature"])[years == 2100][0] > 2
    return sums, above


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path(__file__).resolve().parents[1] / "data/moma_paper/input")
    parser.add_argument("--output", type=Path, default=Path("data/moma_paper/generated/experiment_spending_1001.npz"))
    args = parser.parse_args()
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    data_dir, output = args.data_dir.resolve(), args.output.resolve()

    profiles, sums = [], {name: [] for name in FIELDS}
    batches = np.array_split(np.arange(1, 1002), 8)
    with get_context("spawn").Pool(2, maxtasksperchild=1) as pool:
        for experiment in ALL_EXPERIMENTS:
            run = data_dir / experiment
            actions = welfare_focused(run)
            tasks = [(Path(__file__).resolve().parents[1], run, actions, batch) for batch in batches]
            results = pool.map(simulate_batch, tasks, chunksize=1)
            above = np.concatenate([result[1] for result in results])
            expected = pd.read_csv(run / "05_reeval/payoff_table_1001.csv").set_index(ACTION_COLUMNS)
            np.testing.assert_allclose(above.mean(), expected.loc[actions, "fraction_above_threshold"],
                                       rtol=0, atol=1e-10, err_msg=experiment)
            for name in FIELDS:
                sums[name].append(np.concatenate([result[0][name] for result in results], axis=-1))
            profiles.append("".join("ABCDE"[action] for action in actions))
            print(f"finished {experiment}: {profiles[-1]}", flush=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output, experiments=ALL_EXPERIMENTS, profiles=profiles, regions=REGION_CODES,
        members=np.arange(1, 1002),
        **{name: np.stack(value) for name, value in sums.items()},
    )
    print(f"Saved {output}", flush=True)


if __name__ == "__main__":
    main()
