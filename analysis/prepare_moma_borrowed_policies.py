"""Table S7 footnote test. Can one region do better with a policy found in another experiment?

Starting outcomes are the four of Table S7 (baseline experiment). One region at a time takes every
policy found for it in the other six experiments (their candidate policies and the final solutions of
their single-region searches). The other four regions keep theirs. A policy is better if it is at
least as good in the region's own welfare and in the share of climate members above 2 °C in 2100, and
better in one of them by more than the baseline epsilon. Every policy that is better on the 50 members
of the game is simulated again on 1,001 members. Welfare follows the baseline welfare function.

Writes data/moma_paper/generated/borrowed_policies.csv (one row per borrowed policy that is better on 50 members)
and data/moma_paper/generated/borrowed_policies_summary.csv (one row per outcome and region).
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

from prepare_moma_pathways import ALL_EXPERIMENTS, REGION_CODES
from prepare_moma_single_region_outcomes import PARTS, better, simulate, welfare_of

OUTCOMES = {"Fair and ambitious": "DDDBB", "Reversed burden": "BBEAA",
            "Richer regions pay more": "AEDBB", "Welfare-focused": "CAAAA"}


def borrowed_policies(data_dir):
    """Candidate policies of the baseline, then every other policy found in the other experiments."""
    columns = [[f"{q} {i} {j}" for q, n in PARTS for j in range(n)] for i in range(5)]
    policies, sources = [], []
    for i in range(5):
        own = pd.read_csv(data_dir / "baseline/03_reference/candidates.csv")[columns[i]].to_numpy(float)
        found = {tuple(np.round(row, 12)): (row, "baseline") for row in own}
        for experiment in ALL_EXPERIMENTS:
            if experiment == "baseline":
                continue
            folder = data_dir / experiment
            archives = sorted(folder.glob(f"06_single/profile_*/agent_{i}/final_archive.csv"))
            assert len(archives) == 3, f"{experiment} region {i}: {len(archives)} single-region archives"
            for file in [folder / "03_reference/candidates.csv", *archives]:
                for row in pd.read_csv(file)[columns[i]].to_numpy(float):
                    found.setdefault(tuple(np.round(row, 12)), (row, experiment))
        policies.append([row for row, _ in found.values()])
        sources.append([source for _, source in found.values()])
    return policies, sources


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path(__file__).resolve().parents[1] / "data/moma_paper/input")
    parser.add_argument("--cache", type=Path, required=True, help="folder for the batch results")
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    data_dir = args.data_dir.resolve()
    model_root = Path(__file__).resolve().parents[1]
    args.cache.mkdir(parents=True, exist_ok=True)
    Path("data/moma_paper/generated").mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(model_root))
    config = json.loads((data_dir / "baseline/config.json").read_text())
    policies, sources = borrowed_policies(data_dir)
    size = max(map(len, policies))
    bank = np.array([p + [p[0]] * (size - len(p)) for p in policies])  # filler is never used
    print("borrowed policies per region:", [len(p) - 5 for p in policies], flush=True)

    starts = {name: tuple("ABCDE".index(c) for c in code) for name, code in OUTCOMES.items()}
    profiles, keys = [], []
    for name, start in starts.items():
        profiles.append(start)
        keys.append((name, None, None))
        for i in range(5):
            for action in range(5, len(policies[i])):
                profiles.append(start[:i] + (action,) + start[i + 1:])
                keys.append((name, i, action))

    with get_context("spawn").Pool(args.workers, maxtasksperchild=1) as pool:
        stage1 = args.cache / "borrowed_stage1.pkl"
        first = None
        if stage1.exists():
            with open(stage1, "rb") as handle:
                old_profiles, first = pickle.load(handle)
            if old_profiles != profiles:
                first = None
        if first is None:
            chunks = [profiles[k:k + 200] for k in range(0, len(profiles), 200)]
            first = []
            for n, (results, _) in enumerate(pool.imap(simulate, [(model_root, bank, config, c, None) for c in chunks])):
                first += [r["objectives"] for r in results]
                print(f"50 members: {len(first)} of {len(profiles)} profiles", flush=True)
            with open(stage1, "wb") as handle:
                pickle.dump((profiles, first), handle)
        objectives = dict(zip(keys, first))

        saved = pd.read_csv(data_dir / "baseline/04_game/payoff_table.csv").set_index([f"a{i}" for i in range(5)])
        for name, start in starts.items():
            row = saved.loc[start]
            np.testing.assert_allclose(
                objectives[name, None, None],
                row[[f"welfare_{i}" for i in range(5)] + ["fraction_above_threshold"]].to_numpy(float),
                rtol=0, atol=1e-6, err_msg=f"{name}: saved payoff table, 50 members")

        passing = []
        for (name, i, action), new in objectives.items():
            if i is None:
                continue
            base = objectives[name, None, None]
            if better(new[i], new[5], base[i], base[5], config["epsilons"][i], config["epsilons"][5]):
                passing.append((name, i, action))
        print("better on 50 members:", len(passing), flush=True)

        again = [starts[name] for name in starts] + [starts[n][:i] + (a,) + starts[n][i + 1:] for n, i, a in passing]
        batches = [[int(m) for m in batch] for batch in np.array_split(np.arange(1, 1002), 8)]
        results = pool.map(simulate, [(model_root, bank, config, again, batch) for batch in batches], chunksize=1)

    static = results[0][1]
    full = []
    for k in range(len(again)):
        parts = [result[0][k] for result in results]
        welfare, weights = welfare_of(parts, static, 1001)
        temperature = np.concatenate([part["temperature_2100"] for part in parts])
        assert temperature.size == 1001
        full.append((welfare, float((temperature > 2).mean())))
    before = dict(zip(starts, full[:len(starts)]))
    saved = pd.read_csv(data_dir / "baseline/05_reeval/payoff_table_1001.csv").set_index([f"a{i}" for i in range(5)])
    for name, start in starts.items():
        row = saved.loc[start]
        difference = np.abs(before[name][0] - row[[f"welfare_{i}" for i in range(5)]].to_numpy(float)).max()
        print(f"{name}: welfare differs from the saved 1,001 table by {difference:.2e}", flush=True)
        assert difference < 1e-5
        np.testing.assert_allclose(before[name][1], row["fraction_above_threshold"], rtol=0, atol=1e-10)

    def change(after, old, weight):
        return 100 * (((after + weight) / (old + weight)) ** (-1 / (static["elasticity"] - 1)) - 1)

    rows = []
    for (name, i, action), (welfare, share) in zip(passing, full[len(starts):]):
        base50 = objectives[name, None, None]
        new50 = objectives[name, i, action]
        base_welfare, base_share = before[name]
        e_w, e_f = config["epsilons"][i], config["epsilons"][5]
        no_worse = welfare[i] >= base_welfare[i] and share <= base_share + 1e-12
        rows.append({
            "outcome": name, "policies": OUTCOMES[name], "region": REGION_CODES[i],
            "source_experiment": sources[i][action], "policy_number": action,
            "share_50_before": base50[5], "share_50_after": new50[5],
            "welfare_change_percent_50": change(new50[i], base50[i], weights[i]),
            "share_1001_before": base_share, "share_1001_after": share,
            "welfare_change_percent_1001": change(welfare[i], base_welfare[i], weights[i]),
            "better_1001": bool(no_worse and (welfare[i] > base_welfare[i] + e_w or share < base_share - e_f)),
            "better_1001_any_size": bool(no_worse and (welfare[i] > base_welfare[i] or share < base_share)),
        })
    table = pd.DataFrame(rows)
    table.to_csv("data/moma_paper/generated/borrowed_policies.csv", index=False)

    summary = []
    for name in starts:
        for i, code in enumerate(REGION_CODES):
            part = table[(table.outcome == name) & (table.region == code)]
            summary.append({
                "outcome": name, "policies": OUTCOMES[name], "region": code,
                "borrowed_tried": len(policies[i]) - 5, "better_50": len(part),
                "better_1001": int(part.better_1001.sum()) if len(part) else 0,
                "better_1001_any_size": int(part.better_1001_any_size.sum()) if len(part) else 0,
            })
    pd.DataFrame(summary).to_csv("data/moma_paper/generated/borrowed_policies_summary.csv", index=False)
    print(pd.DataFrame(summary).to_string(index=False), flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
