"""
Check how much of [0, 1] the three MOMA policy inputs cover (fix 3).

The MOMA policies observe the global temperature, its five-year change and the
macro-region consumption per capita, each min-max scaled with the bounds of the
config and clipped to [0, 1]. This script runs model_wrapper_momadps with two fixed
policies instead of the RBFs, so the inputs come from the wrapper's own code:

- no mitigation: output 0, so the rate stays at the 1% floor;
- fast mitigation: output 1, so the rate starts at 4% and rises by 4% a year.

It records the raw inputs (the wrapper runs with bounds wide enough that nothing
is clipped) and reports, for each input and each set of bounds, the range of the
scaled input, the share of values clipped at 0 or 1, and the share of [0, 1]
covered.

Usage, from the repository root:

    python analysis/check_moma_input_scaling.py \
        --config analysis/momadps_config.json \
        --compare consumption_min=20 consumption_max=3500 \
                  min_temperature_change=-0.5 max_temperature_change=2.0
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

INPUTS = {  # input row of the RBF -> (name, lower-bound key, upper-bound key)
    0: ("temperature", "min_temperature", "max_temperature"),
    1: ("temperature change", "min_temperature_change", "max_temperature_change"),
    2: ("consumption per capita", "consumption_min", "consumption_max"),
}
POLICIES = {"no mitigation": 0.0, "fast mitigation": 1.0}
OPEN_BOUND = 1e6  # wide enough that no input is clipped


def raw_inputs(config: dict, policy_output: float) -> dict[int, np.ndarray]:
    """The unscaled RBF inputs of one run with a fixed policy output."""
    import moma_sites
    from justice.util.EMA_model_wrapper import model_wrapper_momadps
    from solvers.emodps.rbf import RBF

    open_config = dict(config)
    for _, low, high in INPUTS.values():
        open_config[low], open_config[high] = -OPEN_BOUND, OPEN_BOUND

    captured = []
    original = RBF.apply_rbfs

    def fixed_policy(self, inputs):
        captured.append(np.array(inputs, copy=True))
        return np.full(inputs.shape[1], policy_output)

    RBF.apply_rbfs = fixed_policy
    try:
        moma_sites.reset_models()
        model_wrapper_momadps(**moma_sites.momadps_kwargs(open_config))
    finally:
        RBF.apply_rbfs = original
        moma_sites.reset_models()

    values = np.stack(captured)  # calls x inputs x SOWs
    return {row: values[:, row, :] * (2 * OPEN_BOUND) - OPEN_BOUND for row in INPUTS}


def coverage(raw: np.ndarray, low: float, high: float) -> dict:
    scaled = (raw - low) / (high - low)
    clipped = np.clip(scaled, 0.0, 1.0)
    return {
        "min": float(clipped.min()),
        "max": float(clipped.max()),
        "covered": float(clipped.max() - clipped.min()),
        "at_0": float(np.mean(scaled <= 0.0)),
        "at_1": float(np.mean(scaled >= 1.0)),
    }


def check(config: dict, bounds_sets: dict[str, dict]) -> dict:
    """Coverage of each input under each set of bounds, both policies pooled."""
    runs = {name: raw_inputs(config, output) for name, output in POLICIES.items()}
    report = {"raw": {}, "bounds": {}}
    for row, (name, _, _) in INPUTS.items():
        pooled = np.concatenate([runs[p][row].ravel() for p in POLICIES])
        report["raw"][name] = {
            p: (float(runs[p][row].min()), float(runs[p][row].max())) for p in POLICIES
        }
        for label, bounds in bounds_sets.items():
            _, low, high = INPUTS[row]
            report["bounds"].setdefault(label, {})[name] = coverage(
                pooled, bounds[low], bounds[high]
            )
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--config", default=REPO_ROOT / "analysis" / "momadps_config.json")
    parser.add_argument("--compare", nargs="*", default=[],
                        help="other bounds to report, as key=value")
    args = parser.parse_args()
    config = json.loads(Path(args.config).read_text())

    keys = [k for _, low, high in INPUTS.values() for k in (low, high)]
    bounds_sets = {"config": {k: config[k] for k in keys}}
    if args.compare:
        other = dict(bounds_sets["config"])
        other.update({k: float(v) for k, v in (item.split("=") for item in args.compare)})
        bounds_sets["compare"] = other

    report = check(config, bounds_sets)
    print("Raw inputs (min, max over years, SOWs and macro regions):")
    for name, by_policy in report["raw"].items():
        print(f"  {name:24s} " + "; ".join(
            f"{p}: {lo:.4g} to {hi:.4g}" for p, (lo, hi) in by_policy.items()))
    for label, by_input in report["bounds"].items():
        print(f"\nScaled with the {label} bounds {bounds_sets[label]}:")
        for name, c in by_input.items():
            print(f"  {name:24s} {c['min']:.3f} to {c['max']:.3f} "
                  f"(covers {c['covered']:.0%}; {c['at_0']:.1%} at 0, {c['at_1']:.1%} at 1)")


if __name__ == "__main__":
    main()
