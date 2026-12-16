"""
Run archived NU policies through the two code paths of the Normative Uncertainty
(NU) paper and summarise the outputs for an exact comparison.

The NU paper reproduces with JUSTICE v1.1.0 (tag `v1.1.0`, commit 553ef65). Its two
code paths are:

1. the optimization objective, `model_wrapper_emodps` (50 climate members, the
   reference scenario SSP245), and
2. the re-evaluation of the chosen policies, `run_model_with_optimal_policy`
   (all 1001 climate members).

`record_nu_golden.py` runs the cases with v1.1.0 and writes the golden outputs;
`test_nu_regression.py` runs the same cases with the current code and compares.
This module only uses functions that exist in v1.1.0, so both run the same code.

Each array is compared through a SHA-256 digest of its dtype, shape and bytes, so
the comparison is exact. The last bits depend on the platform (numpy uses its own
AVX-512 exp/log/pow on x86 CPUs that have it, the system math library elsewhere),
so the digests are recorded per environment (`environment_key`). A few small
diagnostic arrays from the reference environment are stored as well: they locate a
difference, and they are the tolerance check where no digests were recorded.
"""

from __future__ import annotations

import hashlib
import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

GOLDEN_DIR = Path(__file__).resolve().parent / "golden"
POLICIES_CSV = GOLDEN_DIR / "nu_policies.csv"
GOLDEN_NPZ = GOLDEN_DIR / "nu_v1.1.0.npz"
GOLDEN_JSON = GOLDEN_DIR / "nu_v1.1.0.json"

V110_COMMIT = "553ef65aafceda6dcc29df5ff8498228a2271102"
REFERENCE_ENVIRONMENT = "Linux-x86_64-numpy1.24.3-avx512"

# Fallback where no digests exist for the environment. Measured on Dec 16, 2026
# between x86_64 with and without AVX-512 and aarch64 (v1.1.0, four SSP2 cases):
# objectives differ by up to 5.6e-11 relative, diagnostics by up to 8.1e-8 absolute.
# The 7b7ba25 growth-limit change moved the welfare objective by 1.1e-6 relative.
OBJECTIVES_RTOL = 1e-9
DIAGNOSTICS_ATOL = 1e-6

# The NU optimization settings, as in run_optimization_adaptive at v1.1.0.
NU_CONFIG = Path("analysis") / "normative_uncertainty_optimization.json"
REFERENCE_SCENARIO_INDEX = 2  # SSP245, the NU reference scenario
REEVALUATION_SCENARIO = "SSP245"
REEVALUATION_CASE = "UTILITARIAN_SSP2_Temperature_Regret"

META_COLUMNS = ["case", "swf", "reference_ssp", "regret_type", "policy_index"]
OBJECTIVES = ["welfare", "fraction_above_threshold"]


# --------------------------------------------------------------------------------
# Environment, digests and summaries
# --------------------------------------------------------------------------------
def environment_key() -> str:
    """Operating system, CPU architecture, numpy version and AVX-512 use."""
    import platform

    try:
        from numpy._core._multiarray_umath import __cpu_features__
    except ImportError:  # numpy < 2
        from numpy.core._multiarray_umath import __cpu_features__
    key = f"{platform.system()}-{platform.machine()}-numpy{np.__version__}"
    if __cpu_features__.get("AVX512F"):
        key += "-avx512"
    return key


def array_digest(values) -> str:
    """SHA-256 of an array's dtype, shape and bytes (C order)."""
    array = np.ascontiguousarray(np.asarray(values))
    if array.dtype == object:
        raise TypeError("object arrays cannot be digested exactly")
    digest = hashlib.sha256()
    digest.update(f"{array.dtype.str}|{array.shape}|".encode())
    digest.update(array.tobytes())
    return digest.hexdigest()


def digest_datasets(datasets: dict, prefix: str = "") -> dict[str, str]:
    """Digest every array in a (possibly nested) dict of model outputs."""
    digests = {}
    for key in sorted(datasets):
        value = datasets[key]
        name = f"{prefix}{key}"
        if isinstance(value, dict):
            digests.update(digest_datasets(value, prefix=f"{name}/"))
        else:
            digests[name] = array_digest(value)
    return digests


# --------------------------------------------------------------------------------
# Policies
# --------------------------------------------------------------------------------
def load_policies() -> pd.DataFrame:
    """The archived NU policies used as test cases (one row per case)."""
    return pd.read_csv(POLICIES_CSV)


def lever_columns(policies: pd.DataFrame) -> list[str]:
    return [c for c in policies.columns if c not in META_COLUMNS + OBJECTIVES]


def build_policies_csv(nu_data_dir: Path, cases: list[dict]) -> pd.DataFrame:
    """Copy the chosen rows of the NU reference sets into one small CSV.

    The rows are copied as text, not re-written from floats: pandas' default CSV
    parser, which the NU pipeline uses, does not round-trip every float exactly, so
    re-written values could differ from the archived ones in the last bit."""
    header, lines = None, []
    for case in cases:
        swf, ssp = case["swf"], case["reference_ssp"]
        path = Path(nu_data_dir) / f"{swf}_{ssp}" / f"{swf}_reference_set.csv"
        file_lines = path.read_text().splitlines()
        if header is None:
            header = file_lines[0]
        if file_lines[0] != header:
            raise ValueError(f"{path} has different columns")
        meta = ",".join(str(case[k]) for k in META_COLUMNS)
        lines.append(f"{meta},{file_lines[1 + case['policy_index']]}")
    POLICIES_CSV.parent.mkdir(parents=True, exist_ok=True)
    POLICIES_CSV.write_text("\n".join([",".join(META_COLUMNS) + "," + header, *lines]) + "\n")
    return load_policies()


def reference_set_text(case: str) -> str:
    """One policy as a one-row reference-set CSV, in the archived text."""
    header, *rows = POLICIES_CSV.read_text().splitlines()
    n_meta = len(META_COLUMNS)
    for row in rows:
        fields = row.split(",", n_meta)
        if fields[0] == case:
            return header.split(",", n_meta)[n_meta] + "\n" + fields[n_meta] + "\n"
    raise KeyError(case)


# --------------------------------------------------------------------------------
# Code path 1: the optimization objective (model_wrapper_emodps)
# --------------------------------------------------------------------------------
def _emodps_constants(repo_root: Path, swf_name: str) -> dict:
    """The EMA constants of run_optimization_adaptive at v1.1.0."""
    from justice.util.data_loader import DataLoader
    from justice.util.enumerations import (
        Abatement,
        DamageFunction,
        Economy,
        WelfareFunction,
    )
    from justice.util.model_time import TimeHorizon

    config = json.loads((repo_root / NU_CONFIG).read_text())
    n_regions = len(DataLoader().REGION_LIST)
    horizon = TimeHorizon(
        start_year=config["start_year"],
        end_year=config["end_year"],
        data_timestep=config["data_timestep"],
        timestep=config["timestep"],
    )
    return {
        "n_regions": n_regions,
        "n_timesteps": len(horizon.model_time_horizon),
        "emission_control_start_timestep": horizon.year_to_timestep(
            year=config["emission_control_start_year"], timestep=config["timestep"]
        ),
        "n_rbfs": config["n_rbfs"],
        "n_inputs_rbf": config["n_inputs"],
        "n_outputs_rbf": n_regions,
        "social_welfare_function_type": WelfareFunction[swf_name].value[0],
        "economy_type": Economy.NEOCLASSICAL.value,
        "damage_function_type": DamageFunction.KALKUHL.value,
        "abatement_type": Abatement.ENERDATA.value,
        "temperature_year_of_interest_index": horizon.year_to_timestep(
            year=config["temperature_year_of_interest"], timestep=config["timestep"]
        ),
        "stochastic_run": config["stochastic_run"],
        "climate_ensemble_members": config["climate_ensemble_members"],
    }


class _CaptureRun:
    """Record what JUSTICE runs and returns, without changing it.

    The NU wrapper keeps the constrained emission control rate and the final
    datasets local; this wraps `JUSTICE.stepwise_run` and `JUSTICE.evaluate` to
    copy them as they pass."""

    def __init__(self, n_regions: int, n_timesteps: int):
        self.shape = (n_regions, n_timesteps)
        self.emission_control_rate = None
        self.datasets = None

    def __enter__(self):
        from justice.model import JUSTICE

        self._cls = JUSTICE
        self._stepwise_run = JUSTICE.stepwise_run
        self._evaluate = JUSTICE.evaluate
        capture = self

        def stepwise_run(model, *args, **kwargs):
            rate = kwargs.get("emission_control_rate", args[0] if args else None)
            timestep = kwargs.get("timestep", args[1] if len(args) > 1 else None)
            if capture.emission_control_rate is None:
                capture.emission_control_rate = np.zeros(
                    (*capture.shape, np.shape(rate)[-1])
                )
            capture.emission_control_rate[:, timestep, :] = rate
            return capture._stepwise_run(model, *args, **kwargs)

        def evaluate(model, *args, **kwargs):
            datasets = capture._evaluate(model, *args, **kwargs)
            capture.datasets = {
                k: (np.array(v, copy=True) if isinstance(v, np.ndarray) else v)
                for k, v in datasets.items()
            }
            return datasets

        JUSTICE.stepwise_run = stepwise_run
        JUSTICE.evaluate = evaluate
        return self

    def __exit__(self, *exc):
        self._cls.stepwise_run = self._stepwise_run
        self._cls.evaluate = self._evaluate
        return False


def _fresh_model():
    """Drop the cached JUSTICE instances, as in a new NU worker process."""
    from justice.model import JUSTICE
    from justice.util.EMA_model_wrapper import model_wrapper_emodps

    JUSTICE.hard_reset()
    if hasattr(model_wrapper_emodps, "justice_instance"):
        del model_wrapper_emodps.justice_instance


def run_emodps_cases(repo_root: Path, policies: pd.DataFrame) -> dict:
    """Run every policy through model_wrapper_emodps, as the NU optimization does.

    Policies are grouped by welfare function. Each group starts from a fresh model
    (a new worker builds JUSTICE once); the following policies of the group run on
    the reset model, as later evaluations in the same worker do."""
    from justice.util.EMA_model_wrapper import model_wrapper_emodps

    levers = lever_columns(policies)
    results = {}
    for swf_name, group in policies.groupby("swf", sort=False):
        constants = _emodps_constants(repo_root, swf_name)
        _fresh_model()
        for _, policy in group.iterrows():
            kwargs = dict(constants)
            kwargs.update({name: float(policy[name]) for name in levers})
            kwargs["ssp_rcp_scenario"] = REFERENCE_SCENARIO_INDEX
            with _CaptureRun(constants["n_regions"], constants["n_timesteps"]) as run:
                welfare, fraction = model_wrapper_emodps(**kwargs)
            results[f"emodps/{policy['case']}"] = _summarise(
                objectives=np.array([welfare, fraction], dtype=float),
                datasets=run.datasets,
                emission_control_rate=run.emission_control_rate,
            )
    _fresh_model()
    return results


# --------------------------------------------------------------------------------
# Code path 2: the re-evaluation of a chosen policy (run_model_with_optimal_policy)
# --------------------------------------------------------------------------------
def run_reevaluation_case(case: str = REEVALUATION_CASE):
    """Re-evaluate one policy with all climate members, as the NU pipeline does."""
    from justice.util.output_data_processor import run_model_with_optimal_policy

    _fresh_model()
    with tempfile.TemporaryDirectory() as tmp:
        csv_path = Path(tmp) / "reference_set.csv"
        csv_path.write_text(reference_set_text(case))
        scenario_data, _ = run_model_with_optimal_policy(
            scenario_list=[REEVALUATION_SCENARIO],
            path_to_rbf_weights=str(csv_path),
            rbf_policy_index=0,
        )
    datasets = scenario_data[REEVALUATION_SCENARIO]
    summary = _summarise(
        objectives=None,
        datasets=datasets,
        emission_control_rate=datasets["constrained_emission_control_rate"],
    )
    del scenario_data, datasets
    _fresh_model()
    return {f"reevaluation/{case}": summary}


# --------------------------------------------------------------------------------
def _summarise(objectives, datasets: dict, emission_control_rate) -> dict:
    """Digests of every output, plus small arrays to locate a difference."""
    temperature = np.asarray(datasets["global_temperature"])
    rate = np.asarray(emission_control_rate)
    diagnostics = {
        "global_temperature_mean": temperature.mean(axis=1),
        "global_temperature_p95": np.percentile(temperature, 95, axis=1),
        "emission_control_rate_mean": rate.mean(axis=2),
    }
    digests = digest_datasets(datasets, prefix="datasets/")
    digests["emission_control_rate"] = array_digest(rate)
    if objectives is not None:
        digests["objectives"] = array_digest(objectives)
    return {"objectives": objectives, "digests": digests, "diagnostics": diagnostics}


def to_npz_dict(results: dict) -> dict[str, np.ndarray]:
    flat = {}
    for case, summary in results.items():
        if summary["objectives"] is not None:
            flat[f"{case}/objectives"] = summary["objectives"]
        for name, values in summary["diagnostics"].items():
            flat[f"{case}/{name}"] = values
    return flat
