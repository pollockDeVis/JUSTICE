"""
Game files, the MOMA problem they define, and the archives the optimizations leave.

A game file is a MOMA config (the keys of analysis/momadps_config.json) plus

    "game": {"name": "g1", "seeds": [66], "islands": 5,
             "nfe_per_island": 200000, "pilot_nfe_per_island": 20000}

and, where the game needs them, further moma_options. Region-specific options are
written by macro-region name (MomaOptions).
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from analysis.moma_pipeline.runfolder import REPO_ROOT, StageFailed

GAME_KEY = "game"
MAPPING_BASE_PATH = "data/input"  # relative to the repository root
SCENARIO = 2  # SSP245, the MOMA reference scenario (run_optimization default)

WELFARE = [
    "macro_welfare_R5ASIA",
    "macro_welfare_R5LAM",
    "macro_welfare_R5MAF",
    "macro_welfare_R5OECD",
    "macro_welfare_R5REF",
]
FRACTION = "fraction_above_threshold"
OBJECTIVES = [*WELFARE, FRACTION]

FINAL_ARCHIVE = "final_archive.csv"
INTERMEDIATE = "mm_intermediate"


def macro_region_names(mapping_base_path: str | Path = MAPPING_BASE_PATH) -> list[str]:
    """The macro regions in the model's order: the keys of R5_regions.json."""
    path = Path(mapping_base_path)
    if not path.is_absolute():
        path = REPO_ROOT / path
    return list(json.loads((path / "R5_regions.json").read_text()))


def check_game(config: Mapping[str, Any]) -> dict:
    """The game block of a game config, checked; also checks its moma_options."""
    from justice.util.moma_options import MomaOptions

    game = config.get(GAME_KEY)
    if not isinstance(game, Mapping):
        raise StageFailed(f'the game file has no "{GAME_KEY}" block')
    required = {
        "name": str,
        "seeds": list,
        "islands": int,
        "nfe_per_island": int,
        "pilot_nfe_per_island": int,
    }
    for key, kind in required.items():
        if not isinstance(game.get(key), kind):
            raise StageFailed(f'game block: "{key}" must be a {kind.__name__}')
    seeds = game["seeds"]
    if not seeds or not all(isinstance(s, int) for s in seeds):
        raise StageFailed('game block: "seeds" must be a non-empty list of integers')
    if len(set(seeds)) != len(seeds):
        raise StageFailed(f'game block: "seeds" has duplicates: {seeds}')
    try:
        options = MomaOptions.from_config(config)
        options.check_region_names(macro_region_names())
    except ValueError as error:
        raise StageFailed(f"moma_options: {error}") from error
    unknown = [s for s in options.borg_preseed_seeds or [] if s not in seeds]
    if unknown:
        raise StageFailed(
            f"moma_options: borg_preseed_seeds {unknown} are not game seeds {seeds}"
        )
    return dict(game)


def load_game(path: str | Path) -> dict:
    config = json.loads(Path(path).read_text(encoding="utf-8"))
    check_game(config)
    return config


# --------------------------------------------------------------------------------
# The problem: wrapper constants and levers, as run_optimization_momadps builds them
# --------------------------------------------------------------------------------
def wrapper_constants(
    config: Mapping[str, Any], mapping_base_path: str = MAPPING_BASE_PATH
) -> dict:
    """The constants run_optimization_momadps gives model_wrapper_momadps."""
    from justice.util.data_loader import DataLoader
    from justice.util.enumerations import (
        Abatement,
        DamageFunction,
        Economy,
        WelfareFunction,
    )
    from justice.util.model_time import TimeHorizon
    from justice.util.moma_options import MomaOptions
    from justice.util.regional_configuration import build_macro_region_mapping

    horizon = TimeHorizon(
        start_year=config["start_year"],
        end_year=config["end_year"],
        data_timestep=config["data_timestep"],
        timestep=config["timestep"],
    )
    region_list = DataLoader().REGION_LIST
    region_to_macro, names = build_macro_region_mapping(
        region_list=region_list,
        r5_json_path=Path(mapping_base_path) / "R5_regions.json",
        rice50_json_path=Path(mapping_base_path) / "rice50_regions_dict.json",
    )
    options = MomaOptions.from_config(config)
    options.check_region_names(names)
    constants = {
        "n_regions": len(region_list),
        "n_timesteps": len(horizon.model_time_horizon),
        "emission_control_start_timestep": horizon.year_to_timestep(
            year=config["emission_control_start_year"], timestep=config["timestep"]
        ),
        "n_inputs_rbf": config["n_inputs"],
        "n_outputs_rbf": 1,
        "social_welfare_function_type": WelfareFunction.from_index(0).value[0],
        "economy_type": Economy.NEOCLASSICAL.value,
        "damage_function_type": DamageFunction.KALKUHL.value,
        "abatement_type": Abatement.ENERDATA.value,
        "temperature_year_of_interest_index": horizon.year_to_timestep(
            year=config["temperature_year_of_interest"], timestep=config["timestep"]
        ),
        "stochastic_run": config["stochastic_run"],
        "climate_ensemble_members": config.get("climate_ensemble_members"),
        "region_to_macro": region_to_macro.tolist(),
        "macro_region_names": list(names),
        "n_macro_regions": len(names),
        "moma_options": options.to_dict(),
    }
    for key in [
        "min_temperature",
        "max_temperature",
        "min_temperature_change",
        "max_temperature_change",
        "consumption_min",
        "consumption_max",
    ]:
        constants[key] = config[key]
    return constants


def levers(config: Mapping[str, Any]) -> tuple[list[str], np.ndarray, np.ndarray]:
    """Lever names and bounds of the joint MOMA problem, in run_optimization's order:
    per macro region its centers, radii and weights."""
    from justice.util.moma_options import MomaOptions
    from run_optimization import SMALL_NUMBER
    from solvers.emodps.rbf import RBF

    radius_max = MomaOptions.from_config(config).rbf_radius_max

    n_inputs = int(config["n_inputs"])
    (n_centers,), (n_radii,), (n_weights,) = RBF(
        n_rbfs=n_inputs + 2, n_inputs=n_inputs, n_outputs=1
    ).get_shape()
    names, lows, highs = [], [], []
    for m in range(len(macro_region_names())):
        for prefix, length, low, high in [
            ("center", n_centers, -1.0, 1.0),
            ("radii", n_radii, SMALL_NUMBER, radius_max),
            ("weights", n_weights, SMALL_NUMBER, 1.0),
        ]:
            for i in range(length):
                names.append(f"{prefix} {m} {i}")
                lows.append(low)
                highs.append(high)
    return names, np.array(lows), np.array(highs)


def random_policies(config: Mapping[str, Any], n: int, seed: int = 0) -> pd.DataFrame:
    """n joint policies drawn uniformly within the lever bounds (one row each, drawn
    with numpy's default_rng(seed) in one call)."""
    names, lows, highs = levers(config)
    rng = np.random.default_rng(seed)
    return pd.DataFrame(rng.uniform(lows, highs, size=(n, len(names))), columns=names)


def reset_models() -> None:
    """Drop the JUSTICE instances the wrappers cache, so the next evaluation builds
    a model with the climate members of its own config."""
    from justice.model import JUSTICE
    from justice.util import EMA_model_wrapper as wrappers

    JUSTICE.hard_reset()
    for name in ["model_wrapper_momadps", "model_wrapper_momadps_single_agent"]:
        function = getattr(wrappers, name)
        if hasattr(function, "justice_instance"):
            del function.justice_instance


def evaluate(
    config: Mapping[str, Any], policies: pd.DataFrame, scenario: int = SCENARIO
) -> pd.DataFrame:
    """The objectives of each policy (row), from model_wrapper_momadps."""
    from justice.util.EMA_model_wrapper import model_wrapper_momadps

    constants = wrapper_constants(config)
    reset_models()
    rows = []
    for _, policy in policies.iterrows():
        kwargs = {**constants, **policy.to_dict(), "ssp_rcp_scenario": scenario}
        rows.append(model_wrapper_momadps(**kwargs))
    return pd.DataFrame(rows, columns=OBJECTIVES, index=policies.index)


# --------------------------------------------------------------------------------
# Archives
# --------------------------------------------------------------------------------
def read_archive(path: Path | str) -> pd.DataFrame:
    """An archive CSV, with every float read back exactly as written."""
    return pd.read_csv(path, float_precision="round_trip")


def island_final_archives(folder: Path) -> tuple[list[pd.DataFrame], str]:
    """The final archive of each island of an optimization folder: the last
    snapshot of mm_intermediate/mm_<i>/<nfe>.csv (MM-Borg). Without island
    snapshots (EpsNSGAII, MS-Borg) the run's final archive is the only island."""
    folder = Path(folder)
    intermediate = folder / INTERMEDIATE
    islands = []
    if intermediate.is_dir():
        island_dirs = sorted(
            (
                d
                for d in intermediate.iterdir()
                if d.is_dir() and d.name.startswith("mm_")
            ),
            key=lambda d: int(d.name.split("_")[1]),
        )
        for island in island_dirs:
            snapshots = [p for p in island.glob("*.csv") if p.stem.isdigit()]
            if snapshots:
                islands.append(read_archive(max(snapshots, key=lambda p: int(p.stem))))
    if islands:
        return islands, "island snapshots"
    final = folder / FINAL_ARCHIVE
    if not final.is_file():
        raise StageFailed(f"no island snapshots and no {FINAL_ARCHIVE} in {folder}")
    return [read_archive(final)], FINAL_ARCHIVE


def final_archives(folder: Path) -> list[tuple[str, pd.DataFrame]]:
    """Every final archive of an optimization folder, labelled: the last snapshot of
    each island ("island_<i>", MM-Borg) and the archive the optimizer returned
    ("final")."""
    folder = Path(folder)
    archives = []
    intermediate = folder / INTERMEDIATE
    if intermediate.is_dir():
        for island in sorted(
            intermediate.glob("mm_*"), key=lambda d: int(d.name.split("_")[1])
        ):
            snapshots = [p for p in island.glob("*.csv") if p.stem.isdigit()]
            if snapshots:
                last = max(snapshots, key=lambda p: int(p.stem))
                archives.append(
                    (f"island_{island.name.split('_')[1]}", read_archive(last))
                )
    if (folder / FINAL_ARCHIVE).is_file():
        archives.append(("final", read_archive(folder / FINAL_ARCHIVE)))
    if not archives:
        raise StageFailed(f"no archive in {folder}")
    return archives


def save_results(results: Any, folder: Path) -> None:
    """Write the optimizer's final archive (and its epsilon progress) as CSV."""
    folder = Path(folder)
    convergence = None
    if isinstance(results, tuple):
        results, convergence = results
    pd.DataFrame(results).to_csv(folder / FINAL_ARCHIVE, index=False)
    if convergence is not None:
        pd.DataFrame(convergence).to_csv(folder / "epsilon_progress.csv", index=False)


def objective_values(archives: Sequence[pd.DataFrame]) -> np.ndarray:
    return pd.concat(archives, ignore_index=True)[OBJECTIVES].to_numpy(float)
