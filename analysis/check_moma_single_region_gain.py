"""Table S7b: what each region gains in its own single-region search (50 climate members).

For each starting outcome and region, take the policies from the search that are better than the
current one (same rule as test n) and stay no worse on the share when simulated again on 50
members. If several are, keep the one with the most welfare. No model
runs are made. Needs the output of check_moma_single_region_deviation.py.
Run:    python analysis/check_moma_single_region_gain.py
Output: data/moma_paper/input/single_region/single_region_search_50.csv
"""
import sys
from pathlib import Path
sys.dont_write_bytecode = True
import pandas as pd
import check_moma_single_region_deviation as tn

rows, _, _ = tn.cases()
check = pd.read_csv(tn.INPUT / "single_region/single_region_deviation_1001.csv")
better = [r for r in rows if r[2] >= 0]
assert [(r[1], tn.NAMES[r[2]]) for r in better] == list(zip(check.policies, check.region))
rows = [r for r, ok in zip(better, check.share_50_after <= check.share_50_before + 1e-9) if ok]
table = []
for _, code in tn.WANT:
    start = tn.folder(code)[1]
    for i, region in enumerate(tn.NAMES):
        found = [r for r in rows if r[1] == code and r[2] == i]
        best = max(found, key=lambda r: r[5]) if found else None
        table.append({"start": code, "region": region, "better_policies": len(found),
                      "welfare_before": start["welfare"][i], "welfare_after": best[5] if best else None,
                      "share_before": start["fraction"], "share_after": best[4] if best else None})
pd.DataFrame(table).to_csv(tn.INPUT / "single_region/single_region_search_50.csv", index=False)
