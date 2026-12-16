"""
The stages before and of the joint optimization: prepilot, pilot, epsilons, joint.

prepilot  evaluates random policies; pilot epsilon = 2% of each welfare range
pilot     joint optimization with the pilot epsilons, first seed of the game
epsilons  final epsilons from the pilot front (analysis/pilot_epsilons.py)
joint     the joint optimization with the final epsilons, one seed
"""

from __future__ import annotations

import os
import random
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from analysis import pilot_epsilons as pe
from analysis.moma_pipeline import game as g
from analysis.moma_pipeline.runfolder import (
    RunFolder,
    Stage,
    StageFailed,
    log,
    mpi_rank,
    read_json,
    run_stage,
    sha256,
    write_json,
)

N_PREPILOT_POLICIES = 100
PREPILOT_SEED = 0
PILOT_WELFARE_SHARE = 0.02  # pilot epsilon: 2% of the welfare range of the policies
FRACTION_EPSILON = 0.01
EPSILON_SHARES = (0.01, 0.02, 0.05)  # tried in this order on the pilot front
MAX_FRONT_SIZE = 2000

PREPILOT_DIR = "00_prepilot"
PILOT_DIR = "01_pilot"
JOINT_DIR = "02_joint"
PILOT_CONFIG = "config_pilot.json"


# --- stage objects (shared with the later stages) ---------------------------------
def prepilot_stage(run: RunFolder) -> Stage:
    return run.stage("prepilot", PREPILOT_DIR)


def pilot_stage(run: RunFolder) -> Stage:
    return run.stage("pilot", PILOT_DIR, mpi=True)


def epsilons_stage(run: RunFolder) -> Stage:
    return run.stage(
        "epsilons",
        PILOT_DIR,
        marker="DONE.epsilons",
        outputs=["pilot_report.json", "epsilons.json"],
    )


def joint_stage(run: RunFolder, seed: int) -> Stage:
    return run.stage(f"joint_seed_{seed}", f"{JOINT_DIR}/seed_{seed}", mpi=True)


def joint_seeds(run: RunFolder) -> list[int]:
    return [int(s) for s in run.game["seeds"]]


# --- prepilot ---------------------------------------------------------------------
def prepilot(
    game_file: Path, run_path: Path, n_policies: int = N_PREPILOT_POLICIES
) -> int:
    """Copy the game file to <run>/config.json, start manifest.json, evaluate random
    policies and set the pilot epsilons from their welfare ranges."""
    game_file = Path(game_file).resolve()
    run = RunFolder(run_path)
    config = g.load_game(game_file)
    stage = prepilot_stage(run)

    known = run.read_manifest().get("game_sha256")
    if known is not None and known != sha256(game_file):
        print(
            f"error: {game_file} changed since this run folder was created "
            f"({run.manifest_path}). Start a new run folder, or delete "
            f"{run.path} if the old run is not needed.",
            flush=True,
        )
        return 1

    def body() -> None:
        run.write_config(config)
        run.create_manifest(game_file, config)
        policies = g.random_policies(config, n_policies, seed=PREPILOT_SEED)
        log(stage.key, f"evaluating {n_policies} random policies")
        objectives = g.evaluate(config, policies)
        pd.concat([policies, objectives], axis=1).to_csv(
            stage.folder / "policies.csv", index=False
        )
        low, high = objectives.min(), objectives.max()
        ranges = {
            name: {
                "min": float(low[name]),
                "max": float(high[name]),
                "range": float(high[name] - low[name]),
            }
            for name in g.OBJECTIVES
        }
        epsilons = [PILOT_WELFARE_SHARE * ranges[w]["range"] for w in g.WELFARE]
        epsilons.append(FRACTION_EPSILON)
        write_json(
            stage.folder / "ranges.json",
            {"n_policies": n_policies, "rng_seed": PREPILOT_SEED, "objectives": ranges},
        )
        write_json(
            stage.folder / "pilot_epsilons.json",
            {
                "epsilons": epsilons,
                "objectives": g.OBJECTIVES,
                "rule": f"{PILOT_WELFARE_SHARE:.0%} of each welfare range over "
                f"{n_policies} random policies; {FRACTION_EPSILON} for "
                "the fraction",
            },
        )
        write_json(stage.folder / PILOT_CONFIG, {**config, "epsilons": epsilons})
        if 0.0 in epsilons:
            raise StageFailed(f"a pilot epsilon is 0: {epsilons}")

    return run_stage(
        run,
        stage,
        body,
        arguments={"game_file": str(game_file), "n_policies": n_policies},
    )


# --- optimizations -----------------------------------------------------------------
def _set_islands(config: dict, optimizer: str) -> None:
    """BORG_ISLANDS from the game block; a different value in the environment is an
    error, since it would silently change the run."""
    if optimizer != "MMBorgMOEA":
        return
    islands = str(config["game"]["islands"])
    given = os.environ.get("BORG_ISLANDS")
    if given is not None and given != islands:
        raise StageFailed(f"BORG_ISLANDS={given}, but the game has {islands} islands")
    os.environ["BORG_ISLANDS"] = islands


def optimize(
    config_path: Path, folder: Path, seed: int, nfe: int, settings: dict
) -> Any:
    """run_optimization_momadps into folder (every MPI rank calls it); rank 0 then
    writes the final archive."""
    from justice.util.enumerations import Evaluator, Optimizer
    from run_optimization import run_optimization_momadps

    config = read_json(config_path)
    _set_islands(config, settings["optimizer"])
    g.reset_models()
    random.seed(seed)
    np.random.seed(seed)
    results = run_optimization_momadps(
        config_path=str(config_path),
        nfe=int(nfe),
        population_size=int(settings["population_size"]),
        seed=int(seed),
        optimizer=Optimizer[settings["optimizer"]],
        evaluator=Evaluator.SequentialEvaluator,
        reference_ssp_rcp_scenario_index=g.SCENARIO,
        mapping_base_path=g.MAPPING_BASE_PATH,
        run_dir=str(folder),
        max_time_hours=settings.get("max_time_hours"),
        output_frequency=settings.get("output_frequency"),
        log_evaluations=bool(settings.get("log_evaluations")),
    )
    if mpi_rank() == 0:
        g.save_results(results, folder)
    return results


def pilot(run_path: Path, nfe: int | None, settings: dict) -> int:
    run = RunFolder(run_path)
    stage = pilot_stage(run)
    config = run.read_config()
    seed = int(config["game"]["seeds"][0])
    nfe = int(nfe if nfe is not None else config["game"]["pilot_nfe_per_island"])
    pilot_config = prepilot_stage(run).folder / PILOT_CONFIG

    def body() -> None:
        run.require(prepilot_stage(run))
        optimize(pilot_config, stage.folder, seed, nfe, settings)

    return run_stage(run, stage, body, arguments={"nfe": nfe, **settings}, seeds=[seed])


def epsilons(run_path: Path) -> int:
    run = RunFolder(run_path)
    stage = epsilons_stage(run)

    def body() -> None:
        run.require(pilot_stage(run))
        pilot_eps = read_json(prepilot_stage(run).folder / "pilot_epsilons.json")
        archives, source = g.island_final_archives(stage.folder)
        report = pe.analyse(archives, pilot_eps["epsilons"])
        report.update(
            source=source, n_islands=len(archives), pilot_epsilons=pilot_eps["epsilons"]
        )
        merged = g.objective_values(archives)
        welfare_ranges = [report["ranges"][w] for w in g.WELFARE]
        steps = []
        for share in EPSILON_SHARES:
            eps = [share * r for r in welfare_ranges] + [FRACTION_EPSILON]
            size = len(pe.nondominated(merged, eps))
            steps.append({"welfare_share": share, "epsilons": eps, "front_size": size})
            if size <= MAX_FRONT_SIZE:
                break
        report["epsilon_steps"] = steps
        write_json(stage.folder / "pilot_report.json", report)
        if any(check != "ok" for check in report["direction_checks"]):
            raise StageFailed(
                f"direction check of the pilot islands: {report['direction_checks']} "
                "(see pilot_report.json)"
            )
        chosen = steps[-1]
        if 0.0 in chosen["epsilons"]:
            raise StageFailed(f"an epsilon is 0: {chosen['epsilons']}")
        write_json(
            stage.folder / "epsilons.json",
            {
                "epsilons": chosen["epsilons"],
                "objectives": g.OBJECTIVES,
                "welfare_share": chosen["welfare_share"],
                "front_size": chosen["front_size"],
                "steps": steps,
            },
        )
        config = run.read_config()
        config["epsilons"] = chosen["epsilons"]
        run.write_config(config)
        log(
            stage.key,
            f"epsilons {chosen['epsilons']} "
            f"({chosen['welfare_share']:.0%} of the welfare ranges)",
        )

    return run_stage(run, stage, body)


def joint(run_path: Path, seed: int, nfe: int | None, settings: dict) -> int:
    run = RunFolder(run_path)
    stage = joint_stage(run, seed)
    config = run.read_config()
    nfe = int(nfe if nfe is not None else config["game"]["nfe_per_island"])

    if seed not in joint_seeds(run):
        raise StageFailed(f"seed {seed} is not a seed of the game: {joint_seeds(run)}")

    def body() -> None:
        run.require(epsilons_stage(run))
        optimize(run.config_path, stage.folder, seed, nfe, settings)

    return run_stage(
        run,
        stage,
        body,
        arguments={"nfe": nfe, "epsilons": config["epsilons"], **settings},
        seeds=[seed],
    )
