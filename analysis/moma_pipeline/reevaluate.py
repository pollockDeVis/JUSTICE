"""
Re-evaluation on all 1001 climate members (stage reevaluate).

The policies are trained on the 50 members of the config and re-evaluated on all
of them (a decision of 16 December). The stage simulates the focal profiles with
all members and saves their datasets as notebook section 3 expects. With --payoff
it also computes the payoff table on all members, its Pareto-Nash set, and how many
of the undominated equilibria of the 50-member game are still equilibria (check X3
of the plan).
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from analysis.moma_pipeline import game as g
from analysis.moma_pipeline.postprocess import (
    ACTIONS,
    CANDIDATES,
    PARETO_NASH,
    candidates_stage,
    equilibria_stage,
    pareto_nash_table,
    read_focal,
    sort_payoff_rows,
)
from analysis.moma_pipeline.runfolder import (
    RunFolder,
    Stage,
    StageFailed,
    log,
    run_stage,
    write_json,
)

REEVAL_DIR = "05_reeval"
ALL_MEMBERS_CONFIG = "config_all_members.json"
SIMULATIONS = "simulations"
PAYOFF_ALL = "payoff_table_1001.csv"
PARETO_NASH_ALL = "pareto_nash_1001.csv"
N_PROFILES = 5**5


def reevaluate_stage(run: RunFolder) -> Stage:
    return run.stage("reevaluate", REEVAL_DIR)


def reevaluate_payoff_stage(run: RunFolder) -> Stage:
    return run.stage(
        "reevaluate_payoff",
        REEVAL_DIR,
        marker="DONE.payoff",
        outputs=[PAYOFF_ALL, PARETO_NASH_ALL, "x3.json"],
    )


def all_members_config(config: dict) -> dict:
    """The config without its climate members: the model then runs all 1001."""
    return {k: v for k, v in config.items() if k != "climate_ensemble_members"}


def reevaluate(run_path: Path, workers: int, payoff: bool = False) -> int:
    run = RunFolder(run_path)
    code = focal(run)
    if code != 0 or not payoff:
        return code
    return payoff_all_members(run, workers)


def focal(run: RunFolder) -> int:
    """The focal profiles on all members, saved with the datasets of
    DEFAULT_DATASETS_TO_SAVE, and their objectives next to the 50-member ones."""
    from justice.util.pareto_nash_simulate import simulate_nash_profiles_by_row_index

    stage = reevaluate_stage(run)

    def body() -> None:
        run.require(equilibria_stage(run))
        config_path = stage.folder / ALL_MEMBERS_CONFIG
        write_json(config_path, all_members_config(run.read_config()))
        profiles = read_focal(run)["profiles"]
        rows = sorted({int(p["row"]) for p in profiles})
        g.reset_models()
        simulate_nash_profiles_by_row_index(
            nash_profiles_csv=str(equilibria_stage(run).folder / PARETO_NASH),
            policy_5row_csv=str(candidates_stage(run).folder / CANDIDATES),
            config_path=str(config_path),
            out_dir=str(stage.folder / SIMULATIONS),
            selected_profile_indices=rows,
            scenario=g.SCENARIO,
            mapping_base_path=g.MAPPING_BASE_PATH,
        )
        g.reset_models()
        summary = []
        for profile in profiles:
            meta = json.loads(
                (
                    stage.folder
                    / SIMULATIONS
                    / f"meta_nash_profile_{profile['row']}.json"
                ).read_text()
            )
            objectives = [float(v) for v in meta["objectives"]]
            summary.append(
                {
                    "profile": profile["profile"],
                    "label": profile["label"],
                    "row": profile["row"],
                    "actions": profile["actions"],
                    "welfare_50": profile["welfare"],
                    "fraction_50": profile["fraction"],
                    "welfare_1001": objectives[:-1],
                    "fraction_1001": objectives[-1],
                }
            )
        write_json(stage.folder / "focal_objectives.json", {"profiles": summary})

    return run_stage(run, stage, body)


def payoff_all_members(run: RunFolder, workers: int, chunksize: int = 8) -> int:
    """The payoff table on all members (X3): its Pareto-Nash set, and the share of
    the 50-member undominated equilibria that are still equilibria."""
    from justice.util.pareto_nash_search import run_5pow5_payoff_table

    stage = reevaluate_payoff_stage(run)

    def body() -> None:
        run.require(equilibria_stage(run))
        out = stage.folder / PAYOFF_ALL
        log(stage.key, f"payoff table on all members with {workers} workers")
        run_5pow5_payoff_table(
            policy_csv_path=str(candidates_stage(run).folder / CANDIDATES),
            config_path=str(run.config_path),
            out_csv_path=str(out),
            scenario=g.SCENARIO,
            mapping_base_path=g.MAPPING_BASE_PATH,
            n_workers=int(workers),
            chunksize=chunksize,
            climate_ensemble_members=None,
        )
        sort_payoff_rows(out)
        if len(pd.read_csv(out)) != N_PROFILES:
            raise StageFailed(f"{out} does not have {N_PROFILES} profiles")
        pn_all = pareto_nash_table(out)
        pn_all.to_csv(stage.folder / PARETO_NASH_ALL, index=False)
        write_json(
            stage.folder / "x3.json",
            compare_games(
                pd.read_csv(equilibria_stage(run).folder / PARETO_NASH), pn_all
            ),
        )

    return run_stage(
        run, stage, body, arguments={"workers": int(workers), "chunksize": chunksize}
    )


def compare_games(pn_50: pd.DataFrame, pn_all: pd.DataFrame) -> dict:
    """How many undominated equilibria of the 50-member game are equilibria, and
    undominated equilibria, of the game on all members."""

    def profiles(frame: pd.DataFrame) -> set[tuple[int, ...]]:
        return {tuple(int(v) for v in row) for row in frame[ACTIONS].to_numpy()}

    undominated_50 = pn_50[pn_50["is_undominated_equilibrium"]]
    star_50 = profiles(undominated_50)
    equilibria_all = profiles(pn_all)
    star_all = profiles(pn_all[pn_all["is_undominated_equilibrium"]])
    still = star_50 & equilibria_all
    return {
        "undominated_50": len(star_50),
        "pareto_nash_all": len(equilibria_all),
        "undominated_all": len(star_all),
        "still_equilibria": len(still),
        "share_still_equilibria": len(still) / len(star_50) if star_50 else None,
        "still_undominated": len(star_50 & star_all),
        "share_still_undominated": (
            len(star_50 & star_all) / len(star_50) if star_50 else None
        ),
        "lost": sorted(list(p) for p in star_50 - equilibria_all),
    }
