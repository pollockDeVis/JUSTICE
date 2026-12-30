"""Save decile consumption inputs of each experiment's welfare-focused policy.

Same method as prepare_moma_deciles.py (Figure S6), applied to all seven experiments.
The saved arrays can be passed to justice.util.moma_inequality.moma_decile_burden.
"""

import argparse
from multiprocessing import get_context
import os
from pathlib import Path

import numpy as np

from prepare_moma_deciles import FIELDS, sum_batch
from prepare_moma_experiment_spending import welfare_focused
from prepare_moma_pathways import ALL_EXPERIMENTS, REGION_CODES


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path(__file__).resolve().parents[1] / "data/moma_paper/input")
    parser.add_argument("--output", type=Path, default=Path("data/moma_paper/generated/experiment_deciles_1001.npz"))
    args = parser.parse_args()
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    data_dir, output = args.data_dir.resolve(), args.output.resolve()
    members = np.arange(1, 1002)

    profiles, totals = [], {name: [] for name in FIELDS}
    with get_context("spawn").Pool(2, maxtasksperchild=1) as pool:
        for experiment in ALL_EXPERIMENTS:
            run = data_dir / experiment
            actions = welfare_focused(run)
            tasks = [(Path(__file__).resolve().parents[1], run, [actions], batch) for batch in np.array_split(members, 8)]
            results = pool.map(sum_batch, tasks, chunksize=1)
            for name in FIELDS:
                totals[name].append(sum(result[0][name][0] for result in results) / len(members))
            static = results[0][3]
            profiles.append("".join("ABCDE"[action] for action in actions))
            print(f"finished {experiment}: {profiles[-1]}", flush=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output, experiments=ALL_EXPERIMENTS, profiles=profiles, regions=REGION_CODES, members=members,
        **static, **{name: np.stack(value) for name, value in totals.items()},
    )
    print(f"Saved {output}", flush=True)


if __name__ == "__main__":
    main()
