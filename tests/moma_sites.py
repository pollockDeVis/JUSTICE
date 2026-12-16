"""
Helpers to drive the MOMA code paths in tests.

The MOMA (multi-objective multi-agent) policies are evaluated at five sites:
model_wrapper_momadps, model_wrapper_momadps_single_agent, pareto_nash_search
(_init_worker and _simulate_profile), NashProfileSimulator and run_momadps_policy.
These helpers build a small MOMA config (two climate members), random policies in
the archive layout, and the keyword arguments the EMA model passes to the wrappers,
the same way run_optimization_momadps builds its constants.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
MOMA_CONFIG = REPO_ROOT / "analysis" / "momadps_config.json"
MAPPING_DIR = REPO_ROOT / "data" / "input"
N_CLIMATE_MEMBERS = 2
SCENARIO = 2  # SSP245, the MOMA reference scenario


def small_config(moma_options=None) -> dict:
    """The MOMA config with two climate members and the given moma_options block
    (None: no block, which means the v1.1.0 behavior)."""
    config = json.loads(MOMA_CONFIG.read_text())
    config["climate_ensemble_members"] = config["climate_ensemble_members"][:N_CLIMATE_MEMBERS]
    config.pop("moma_options", None)
    if moma_options is not None:
        config["moma_options"] = dict(moma_options)
    return config


def write_config(directory: Path, config: dict) -> Path:
    path = Path(directory) / "momadps_config.json"
    path.write_text(json.dumps(config))
    return path


def rbf_lengths(config: dict) -> tuple[int, int, int]:
    from solvers.emodps.rbf import RBF

    n_inputs = int(config["n_inputs"])
    rbf = RBF(n_rbfs=n_inputs + 2, n_inputs=n_inputs, n_outputs=1)
    centers, radii, weights = rbf.get_shape()
    return centers[0], radii[0], weights[0]


def macro_mapping():
    from justice.util.data_loader import DataLoader
    from justice.util.regional_configuration import build_macro_region_mapping

    region_to_macro, names = build_macro_region_mapping(
        region_list=DataLoader().REGION_LIST,
        r5_json_path=MAPPING_DIR / "R5_regions.json",
        rice50_json_path=MAPPING_DIR / "rice50_regions_dict.json",
    )
    return np.asarray(region_to_macro), list(names)


def random_policy(config: dict, n_macro: int, seed: int = 0) -> dict[str, float]:
    """One joint MOMA policy as archive columns ("center m i", "radii m i", ...)."""
    from justice.util.emission_control_constraint import SMALL_NUMBER

    rng = np.random.default_rng(seed)
    n_centers, n_radii, n_weights = rbf_lengths(config)
    policy = {}
    for m in range(n_macro):
        for i in range(n_centers):
            policy[f"center {m} {i}"] = float(rng.uniform(-1.0, 1.0))
        for i in range(n_radii):
            policy[f"radii {m} {i}"] = float(rng.uniform(SMALL_NUMBER, 1.0))
        for i in range(n_weights):
            policy[f"weights {m} {i}"] = float(rng.uniform(SMALL_NUMBER, 1.0))
    return policy


def wrapper_constants(config: dict) -> dict:
    """The EMA constants of run_optimization_momadps for this config."""
    from justice.util.data_loader import DataLoader
    from justice.util.enumerations import Abatement, DamageFunction, Economy, WelfareFunction
    from justice.util.model_time import TimeHorizon
    from justice.util.moma_options import MomaOptions

    horizon = TimeHorizon(
        start_year=config["start_year"],
        end_year=config["end_year"],
        data_timestep=config["data_timestep"],
        timestep=config["timestep"],
    )
    region_to_macro, names = macro_mapping()
    constants = {
        "n_regions": len(DataLoader().REGION_LIST),
        "n_timesteps": len(horizon.model_time_horizon),
        "emission_control_start_timestep": horizon.year_to_timestep(
            year=config["emission_control_start_year"], timestep=config["timestep"]
        ),
        "n_inputs_rbf": config["n_inputs"],
        "n_outputs_rbf": 1,
        "social_welfare_function_type": WelfareFunction.UTILITARIAN.value[0],
        "economy_type": Economy.NEOCLASSICAL.value,
        "damage_function_type": DamageFunction.KALKUHL.value,
        "abatement_type": Abatement.ENERDATA.value,
        "temperature_year_of_interest_index": horizon.year_to_timestep(
            year=config["temperature_year_of_interest"], timestep=config["timestep"]
        ),
        "stochastic_run": config["stochastic_run"],
        "climate_ensemble_members": config["climate_ensemble_members"],
        "region_to_macro": region_to_macro.tolist(),
        "macro_region_names": names,
        "n_macro_regions": len(names),
        "moma_options": MomaOptions.from_config(config).to_dict(),
        "ssp_rcp_scenario": SCENARIO,
    }
    for key in ["min_temperature", "max_temperature", "min_temperature_change",
                "max_temperature_change", "consumption_min", "consumption_max"]:
        constants[key] = config[key]
    return constants


def momadps_kwargs(config: dict, seed: int = 0) -> dict:
    constants = wrapper_constants(config)
    return {**constants, **random_policy(config, constants["n_macro_regions"], seed)}


def single_agent_kwargs(config: dict, variable_macro_index: int = 0, seed: int = 0) -> dict:
    """Keyword arguments of model_wrapper_momadps_single_agent: one free macro region,
    the others fixed to a random joint policy."""
    constants = wrapper_constants(config)
    n_macro = constants["n_macro_regions"]
    fixed = random_policy(config, n_macro, seed)
    n_centers, n_radii, n_weights = rbf_lengths(config)

    def block(prefix, length):
        return [[fixed[f"{prefix} {m} {i}"] for i in range(length)] for m in range(n_macro)]

    free = {k: v for k, v in random_policy(config, n_macro, seed + 1).items()
            if k.split()[1] == str(variable_macro_index)}
    return {
        **constants,
        "variable_macro_index": variable_macro_index,
        "fixed_centers": block("center", n_centers),
        "fixed_radii": block("radii", n_radii),
        "fixed_weights": block("weights", n_weights),
        **free,
    }


def policy_bank(config: dict, n_actions: int = 5, seed: int = 0) -> np.ndarray:
    """A random policy bank (agents x actions x decision variables), as built by
    build_policy_bank_from_5row_csv."""
    _, names = macro_mapping()
    n_centers, n_radii, n_weights = rbf_lengths(config)
    rows = [random_policy(config, len(names), seed + a) for a in range(n_actions)]
    bank = np.empty((len(names), n_actions, n_centers + n_radii + n_weights))
    for a, row in enumerate(rows):
        for m in range(len(names)):
            bank[m, a] = (
                [row[f"center {m} {i}"] for i in range(n_centers)]
                + [row[f"radii {m} {i}"] for i in range(n_radii)]
                + [row[f"weights {m} {i}"] for i in range(n_weights)]
            )
    return bank


def reset_models():
    """Drop the cached JUSTICE instances, so the next site builds a fresh model."""
    from justice.model import JUSTICE
    from justice.util import EMA_model_wrapper as wrappers

    JUSTICE.hard_reset()
    for name in ["model_wrapper_emodps", "model_wrapper_momadps",
                 "model_wrapper_momadps_single_agent"]:
        function = getattr(wrappers, name)
        if hasattr(function, "justice_instance"):
            del function.justice_instance


def agent_vector(config: dict, policy: dict, agent: int) -> np.ndarray:
    """One agent's policy vector: its centers, radii and weights in blocks."""
    n_centers, n_radii, n_weights = rbf_lengths(config)
    return np.array(
        [policy[f"center {agent} {i}"] for i in range(n_centers)]
        + [policy[f"radii {agent} {i}"] for i in range(n_radii)]
        + [policy[f"weights {agent} {i}"] for i in range(n_weights)]
    )
