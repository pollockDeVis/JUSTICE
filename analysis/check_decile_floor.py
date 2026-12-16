"""
How often the subsistence floor binds in the decile welfare (B5), before G2 and G3.

Runs model_wrapper_momadps with the two fixed policies of
analysis/check_moma_input_scaling.py (no mitigation: the rate stays at 1%; fast
mitigation: 4% in 2025, then 4% more each year), SSP245, the climate members of the
config, and computes the decile consumption of every region from the model outputs
(justice/welfare/decile_welfare.py). It reports:

- the share of (region, year up to 2100, decile) cells below the floor, per macro
  region, overall and for the gate regions; the gate for launching G2 and G3 is at
  most 1% in the no-mitigation run (01_moma_plan.md, section 4.3);
- the regions and years where the floor binds;
- the region-years with a net gain from warming (negative damages), per macro
  region, where the gain elasticity applies;
- with --rebalancing on, the region-years the rebalancing changed, and those whose
  mean is below the floor.

The decile choices have no default here: give them on the command line. Usage, from
the repository root:

    python analysis/check_decile_floor.py --damage-elasticity 0.60 \\
        --gain-elasticity 1.0 --rebalancing off [--json report.json]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(1, str(REPO_ROOT / "tests"))

from analysis.check_moma_input_scaling import POLICIES  # noqa: E402

GATE_SHARE = 0.01
LAST_YEAR = 2100


def run_policy(config: dict, policy_output: float):
    """The JUSTICE model after a run of model_wrapper_momadps with a fixed policy."""
    import moma_sites
    from justice.util.EMA_model_wrapper import model_wrapper_momadps
    from solvers.emodps.rbf import RBF

    original = RBF.apply_rbfs

    def fixed_policy(self, inputs):
        return np.full(inputs.shape[1], policy_output)

    RBF.apply_rbfs = fixed_policy
    try:
        moma_sites.reset_models()
        model_wrapper_momadps(**moma_sites.momadps_kwargs(config))
    finally:
        RBF.apply_rbfs = original
    return model_wrapper_momadps.justice_instance


def report_run(model, settings, gate_regions: list[str]) -> dict:
    import moma_sites
    from justice.welfare import decile_welfare as dw

    region_to_macro, names = moma_sites.macro_mapping()
    regions = [str(r) for r in model.economy.region_list]
    years = np.asarray(model.economy.model_time_horizon, dtype=int)
    upto = years <= LAST_YEAR
    deciles = dw.model_decile_consumption(model, settings)
    at_floor = deciles.at_floor[:, upto, :]

    def share(macros):
        rows = np.isin(np.asarray(names)[region_to_macro], macros)
        return float(at_floor[rows].mean())

    binding = []
    for i in np.flatnonzero(at_floor.any(axis=(1, 2))):
        bound_years = years[upto][at_floor[i].any(axis=1)]
        binding.append({"region": regions[i], "macro": names[region_to_macro[i]],
                        "first_year": int(bound_years.min()),
                        "last_year": int(bound_years.max()),
                        "cells": int(at_floor[i].sum()),
                        "deciles": sorted({int(d) + 1 for d in
                                           np.flatnonzero(at_floor[i].any(axis=0))})})
    gains = {m: int(deciles.gains[region_to_macro == k].sum())
             for k, m in enumerate(names)}
    report = {
        "share_at_floor": {m: share([m]) for m in names},
        "share_at_floor_all": float(at_floor.mean()),
        "gate_regions": gate_regions,
        "share_at_floor_gate_regions": share(gate_regions),
        "binding": binding,
        "gain_region_years": gains,
        "lowest_raw_decile_consumption": float(deciles.raw[:, upto, :].min()),
    }
    if settings.floor_rebalancing and settings.consumption_floor is not None:
        floor = settings.consumption_floor
        mean_below = deciles.raw.mean(axis=-1) <= floor
        changed = deciles.raw.min(axis=-1) < floor
        report["rebalanced_region_years"] = int(changed[:, upto].sum())
        report["region_years_with_mean_below_floor"] = int(mean_below[:, upto].sum())
    return report


def check(config: dict, settings, gate_regions: list[str]) -> dict:
    report = {"settings": {k: getattr(settings, k) for k in settings.__dataclass_fields__},
              "policies": {}}
    for name, output in POLICIES.items():
        model = run_policy(config, output)
        report["policies"][name] = report_run(model, settings, gate_regions)
    no_mitigation = report["policies"]["no mitigation"]["share_at_floor_gate_regions"]
    report["gate"] = {"limit": GATE_SHARE, "no_mitigation_share": no_mitigation,
                      "passed": no_mitigation <= GATE_SHARE}
    return report


def main():
    from justice.welfare.decile_welfare import BUDOLFSON, DecileSettings

    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--config", default=REPO_ROOT / "analysis" / "momadps_config.json")
    parser.add_argument("--damage-elasticity", type=float, required=True)
    parser.add_argument("--gain-elasticity", type=float, required=True)
    parser.add_argument("--rebalancing", choices=["on", "off"], required=True)
    parser.add_argument("--abatement-elasticity", default=BUDOLFSON,
                        help='"budolfson" (default) or a number')
    parser.add_argument("--floor", type=float, default=0.2733,
                        help="thousand USD per person and year")
    parser.add_argument("--gate-regions", nargs="+",
                        default=["R5ASIA", "R5LAM", "R5MAF", "R5OECD", "R5REF"])
    parser.add_argument("--json", type=Path, help="also write the report here")
    args = parser.parse_args()

    config = json.loads(Path(args.config).read_text())
    abatement = args.abatement_elasticity
    settings = DecileSettings(
        damage_income_elasticity=args.damage_elasticity,
        damage_gain_income_elasticity=args.gain_elasticity,
        abatement_income_elasticity=abatement if abatement == BUDOLFSON
        else float(abatement),
        consumption_floor=args.floor,
        floor_rebalancing=args.rebalancing == "on",
    )
    report = check(config, settings, args.gate_regions)
    for name, run in report["policies"].items():
        print(f"\n{name}: cells below the floor, years up to {LAST_YEAR}")
        for macro, value in run["share_at_floor"].items():
            print(f"  {macro:8s} {value:8.3%}")
        print(f"  all      {run['share_at_floor_all']:8.3%}")
        print(f"  gate regions {run['gate_regions']}: "
              f"{run['share_at_floor_gate_regions']:.3%}")
        for row in run["binding"]:
            print(f"    {row['region']:8s} {row['macro']:7s} {row['first_year']}-"
                  f"{row['last_year']}, {row['cells']} cells, deciles {row['deciles']}")
        print(f"  region-years with a net gain: {run['gain_region_years']}")
        if "rebalanced_region_years" in run:
            print(f"  rebalanced region-years: {run['rebalanced_region_years']}, "
                  f"mean below the floor: {run['region_years_with_mean_below_floor']}")
    gate = report["gate"]
    print(f"\ngate: {gate['no_mitigation_share']:.3%} of the cells in the no-mitigation "
          f"run (limit {gate['limit']:.0%}): {'passed' if gate['passed'] else 'FAILED'}")
    if args.json:
        args.json.write_text(json.dumps(report, indent=2, default=str))


if __name__ == "__main__":
    main()
