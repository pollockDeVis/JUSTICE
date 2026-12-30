"""Table S7: what happens when one region changes its policy on its own (baseline experiment).

For each starting outcome and region a search looked for any policy for that region while the other
four stayed fixed. A found policy is better if it is at least as good in both objectives (own welfare,
share of climate runs above 2 C in 2100) and better in one by more than the search tolerance. This
script takes every policy that is better on 50 climate members and simulates it on 1,001 members.

Run:    python analysis/check_moma_single_region_deviation.py      (several minutes, 3 processes)
Output: data/moma_paper/input/single_region/single_region_deviation_1001.csv
"""
import json, os, sys
from multiprocessing import get_context
from pathlib import Path
os.environ.setdefault("OMP_NUM_THREADS", "1")
sys.dont_write_bytecode = True
import warnings; warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "data/moma_paper/input"
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)  # the model reads data/input relative to this folder
import numpy as np, pandas as pd
from justice.util.pareto_nash_simulate import NashProfileSimulator, build_policy_bank_from_5row_csv
KEYS = ["R5ASIA", "R5LAM", "R5MAF", "R5OECD", "R5REF"]
NAMES = ["Asia", "Latin America", "Middle East & Africa", "OECD & EU", "Reforming Economies"]
WANT = [("1 Fair and ambitious", "DDDBB"), ("2 Reversed burden", "BBEAA"), ("3 Welfare-focused", "CAAAA"), ("Partner of 2", "AEDBB")]
SHARE = "fraction_above_threshold"
PARTS = [("center", 15), ("radii", 15), ("weights", 5)]
Q = sum(1.015 ** -t for t in range(286))
D = 1.015 ** -np.arange(286)


def folder(code):
    """The search folder and saved profile of a starting outcome."""
    for run in (INPUT / "single_region_runs/fair_and_ambitious", INPUT / "single_region_runs/same_warming", INPUT / "baseline"):
        for p in json.loads((run / "04_game/focal_profiles.json").read_text())["profiles"]:
            if "".join("ABCDE"[a] for a in p["actions"]) == code and (run / f'06_single/profile_{p["profile"]}').is_dir():
                return run, p
    raise SystemExit("no runs for " + code)


def cases():
    bank, config = build_policy_bank_from_5row_csv(str(INPUT / "baseline/03_reference/candidates.csv"), str(INPUT / "baseline/config.json"), n_agents=5)
    policies, rows = [list(bank[i, :5]) for i in range(5)], []
    for name, code in WANT:
        run, p = folder(code)
        rows.append((name, code, -1, list(p["actions"]), p["fraction"], np.nan))
        for i, key in enumerate(KEYS):
            t = pd.read_csv(run / f'06_single/profile_{p["profile"]}/agent_{i}/final_archive.csv')
            w, s, w0, s0 = t[f"macro_welfare_{key}"], t[SHARE], p["welfare"][i], p["fraction"]
            ok = (w >= w0) & (s <= s0 + 1e-12) & ((w > w0 + config["epsilons"][i]) | (s < s0 - config["epsilons"][5]))
            for r in t[ok].index:
                policies[i].append(t.loc[r, [f"{q} {i} {j}" for q, n in PARTS for j in range(n)]].to_numpy(float))
                a = list(p["actions"]); a[i] = len(policies[i]) - 1
                rows.append((name, code, i, a, float(s[r]), float(w[r])))
    size = max(map(len, policies))
    return rows, np.array([p + [p[0]] * (size - len(p)) for p in policies]), config


def run(members):
    rows, bank, config = cases()
    if members is not None:
        config = {**config, "climate_ensemble_members": members}
    sim, out = NashProfileSimulator(bank, config, mapping_base_path="data/input"), []
    for r in rows:
        o, d = sim.simulate(r[3])
        out.append((np.array(o, float), np.array(sim.macro_cpc_hist, float).sum(2), int((d["global_temperature"][85] > 2).sum()), d["global_temperature"].shape[1], d["global_temperature"][85].sum()))
    return out


def welfare(c):
    return ((c ** -0.45 / -0.45 - 1) * D).sum(1)


if __name__ == "__main__":
    rows, _, config = cases()
    print(len(rows), "simulations per group of climate runs", flush=True)
    groups = [None] + [[int(m) for m in g] for g in np.array_split(np.arange(1, 1002), 8)]
    with get_context("spawn").Pool(3, maxtasksperchild=1) as pool:
        first, *rest = pool.map(run, groups, chunksize=1)
    print("welfare formula against the model:", max(np.abs(welfare(f[1] / f[3]) - f[0][:5]).max() for f in first), flush=True)
    table, base = [], {}
    for n, (name, code, i, a, s50, w50) in enumerate(rows):
        N = sum(g[n][3] for g in rest); assert N == 1001
        w = welfare(sum(g[n][1] for g in rest) / N); s = sum(g[n][2] for g in rest) / N; T = sum(g[n][4] for g in rest) / N
        if i < 0:
            base[code] = (w, s, T, first[n][0]); continue
        w0, s0, T0, f0 = base[code]
        gain = lambda x, y: 100 * (((x + Q) / (y + Q)) ** (-1 / 0.45) - 1)
        table.append({"outcome": name, "policies": code, "region": NAMES[i], "share_50_before": f0[5], "share_50_after": first[n][0][5],
                      "gain_50_%": gain(first[n][0][i], f0[i]), "share_1001_before": s0, "share_1001_after": s, "gain_1001_%": gain(w[i], w0[i]),
                      "mean_warming_change_1001": T - T0, "dominates_1001": bool(w[i] >= w0[i] and s <= s0 + 1e-12 and (w[i] > w0[i] + config["epsilons"][i] or s < s0 - config["epsilons"][5])),
                      "dominates_1001_any_size": bool(w[i] >= w0[i] and s <= s0 + 1e-12 and (w[i] > w0[i] or s < s0))})
    pd.DataFrame(table).to_csv(INPUT / "single_region/single_region_deviation_1001.csv", index=False)
