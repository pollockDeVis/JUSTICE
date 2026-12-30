"""Table S8: all switching regions change policy at once (baseline experiment).

A region switches only to a policy that Pareto dominates its current one, beyond the search margin,
while the other four keep theirs. The policy must still be no worse on the share
when it is simulated again on 50 members (column share_50_after of Table S7). If several do, it takes the one with the most welfare (chosen on
50 climate members). The new five policies are then simulated on 1,001 members.

Needs check_moma_single_region_deviation.py (builds the list of policies) and its output.
Run:    python analysis/check_moma_switch_together.py      (a few minutes)
Output: data/moma_paper/input/single_region/switch_together_dominance_1001.csv
"""
import os, sys
from multiprocessing import get_context
from pathlib import Path
os.environ.setdefault("OMP_NUM_THREADS", "1")
sys.dont_write_bytecode = True
import numpy as np, pandas as pd
import check_moma_single_region_deviation as tn

CODES = ["DDDBB", "BBEAA", "CAAAA", "AEDBB"]


def holding(rows):
    """Start rows, and the better policies that stay better when simulated again on 50 members."""
    check = pd.read_csv(tn.INPUT / "single_region/single_region_deviation_1001.csv")
    found = [r for r in rows if r[2] >= 0]
    assert [(r[1], tn.NAMES[r[2]]) for r in found] == list(zip(check.policies, check.region))
    ok = check.share_50_after <= check.share_50_before + 1e-9
    return [r for r in rows if r[2] < 0] + [r for r, keep in zip(found, ok) if keep]


def switches(rows):
    rows, out = holding(rows), {}
    for code in CODES:
        start = [r for r in rows if r[1] == code and r[2] < 0][0]
        after = list(start[3])
        for i in range(5):
            found = [r for r in rows if r[1] == code and r[2] == i]
            if found:
                after[i] = max(found, key=lambda r: r[5])[3][i]
        out[code] = (list(start[3]), after)
    return out


def run(members):
    rows, bank, config = tn.cases()
    config = {**config, "climate_ensemble_members": members}
    sim, out = tn.NashProfileSimulator(bank, config, mapping_base_path="data/input"), {}
    for code, both in switches(rows).items():
        for when, actions in zip(("before", "after"), both):
            _, data = sim.simulate(actions)
            out[code, when] = (np.array(sim.macro_cpc_hist, float).sum(2), np.asarray(data["global_temperature"][85]))
    return out


if __name__ == "__main__":
    groups = [[int(m) for m in g] for g in np.array_split(np.arange(1, 1002), 8)]
    with get_context("spawn").Pool(2, maxtasksperchild=1) as pool:
        parts = pool.map(run, groups, chunksize=1)
    choice, table = switches(tn.cases()[0]), []
    for code in CODES:
        for when in ("before", "after"):
            consumption = sum(part[code, when][0] for part in parts) / 1001   # mean over members, region by year
            T2100 = np.concatenate([part[code, when][1] for part in parts])
            assert len(T2100) == 1001
            welfare = tn.welfare(consumption)
            for i, region in enumerate(tn.NAMES):
                table.append((code, when, region, int(choice[code][0][i] != choice[code][1][i]),
                              welfare[i], np.median(T2100), (T2100 > 2).mean()))
    pd.DataFrame(table, columns=["start", "when", "region", "switches", "welfare", "median_warming_2100",
                                 "share_above_2C"]).to_csv(tn.INPUT / "single_region/switch_together_dominance_1001.csv", index=False)
