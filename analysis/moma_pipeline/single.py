"""
The deviation test of the focal profiles: one single-agent optimization per focal
profile and region (stage single), then the verdict per profile and region (stage
verdict).

single   run_single_agent_momadps: the region's policy is free, the other four play
         their strategy of the focal profile (candidates.csv, pareto_nash.csv).
verdict  can the region do better on its own? FAIL, PASS or INCONCLUSIVE, judged
         with the joint run's epsilons.
"""

from __future__ import annotations

import random
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from analysis.moma_pipeline import game as g
from analysis.moma_pipeline.optimization import set_islands
from analysis.moma_pipeline.postprocess import (
    CANDIDATES,
    PARETO_NASH,
    candidates_stage,
    equilibria_stage,
    read_focal,
)
from analysis.moma_pipeline.runfolder import (
    RunFolder,
    Stage,
    StageFailed,
    mpi_rank,
    run_stage,
    write_json,
)

SINGLE_DIR = "06_single"
N_PROFILES = 3
N_AGENTS = 5
WELFARE_EPSILON_DIVISOR = 5  # single-agent welfare epsilon: 1/5 of the joint one
FRACTION_EPSILON = 0.01
PASS, FAIL, INCONCLUSIVE = "PASS", "FAIL", "INCONCLUSIVE"


def single_stage(run: RunFolder, profile: int, agent: int) -> Stage:
    return run.stage(
        f"single_p{profile}_a{agent}",
        f"{SINGLE_DIR}/profile_{profile}/agent_{agent}",
        mpi=True,
    )


def verdict_stage(run: RunFolder) -> Stage:
    return run.stage(
        "verdict", SINGLE_DIR, marker="DONE.verdict", outputs=["verdicts.json"]
    )


def single_epsilons(config: Mapping[str, Any], agent: int) -> list[float]:
    """One fifth of the region's welfare epsilon of the joint run, and 0.01."""
    return [
        float(config["epsilons"][agent]) / WELFARE_EPSILON_DIVISOR,
        FRACTION_EPSILON,
    ]


def single(run_path: Path, profile: int, agent: int, nfe: int, settings: dict) -> int:
    from justice.util.enumerations import Evaluator, Optimizer
    from run_optimization import run_single_agent_momadps

    if profile not in range(N_PROFILES) or agent not in range(N_AGENTS):
        raise StageFailed(
            f"--profile must be 0 to {N_PROFILES - 1} and --agent "
            f"0 to {N_AGENTS - 1}, got {profile} and {agent}"
        )
    run = RunFolder(run_path)
    stage = single_stage(run, profile, agent)
    config = run.read_config()
    seed = int(config["game"]["seeds"][0])
    epsilons = single_epsilons(config, agent)

    def body() -> None:
        run.require(equilibria_stage(run))
        row = int(read_focal(run)["profiles"][profile]["row"])
        set_islands(config, settings["optimizer"])
        g.reset_models()
        random.seed(seed)
        np.random.seed(seed)
        results = run_single_agent_momadps(
            config_path=str(run.config_path),
            nash_profiles_path=str(equilibria_stage(run).folder / PARETO_NASH),
            policy_bank_path=str(candidates_stage(run).folder / CANDIDATES),
            policy_index=row,
            variable_macro_index=agent,
            nfe=int(nfe),
            population_size=int(settings["population_size"]),
            seed=seed,
            optimizer=Optimizer[settings["optimizer"]],
            evaluator=Evaluator.SequentialEvaluator,
            reference_ssp_rcp_scenario_index=g.SCENARIO,
            mapping_base_path=g.MAPPING_BASE_PATH,
            epsilons=epsilons,
            run_dir=str(stage.folder),
            max_time_hours=settings.get("max_time_hours"),
            output_frequency=settings.get("output_frequency"),
            log_evaluations=bool(settings.get("log_evaluations")),
        )
        if mpi_rank() == 0:
            g.save_results(results, stage.folder)

    return run_stage(
        run,
        stage,
        body,
        seeds=[seed],
        arguments={
            "profile": profile,
            "agent": agent,
            "nfe": int(nfe),
            "epsilons": epsilons,
            **settings,
        },
    )


# --------------------------------------------------------------------------------
# verdict
# --------------------------------------------------------------------------------
def verdict_of(
    welfare: np.ndarray,
    fraction: np.ndarray,
    w_star: float,
    f_star: float,
    e_w: float,
    e_f: float,
) -> str:
    """FAIL: some point has w >= w* and f <= f*, and exceeds by more than one
    epsilon in at least one of the two (w > w* + e_w or f < f* - e_f): the region
    gains by deviating. PASS: not FAIL, and some point lies within one epsilon of
    (w*, f*) in both. INCONCLUSIVE: neither."""
    welfare, fraction = np.asarray(welfare, float), np.asarray(fraction, float)
    better = (
        (welfare >= w_star)
        & (fraction <= f_star)
        & ((welfare > w_star + e_w) | (fraction < f_star - e_f))
    )
    if better.any():
        return FAIL
    near = (np.abs(welfare - w_star) <= e_w) & (np.abs(fraction - f_star) <= e_f)
    return PASS if near.any() else INCONCLUSIVE


def single_front(folder: Path, agent_name: str) -> pd.DataFrame:
    """Welfare and fraction of every final archive of a single-agent run."""
    welfare = f"macro_welfare_{agent_name}"
    frames = [archive[[welfare, g.FRACTION]] for _, archive in g.final_archives(folder)]
    return pd.concat(frames, ignore_index=True).rename(columns={welfare: "welfare"})


def verdict(run_path: Path) -> int:
    run = RunFolder(run_path)
    stage = verdict_stage(run)

    def body() -> None:
        stages = {
            (p, k): single_stage(run, p, k)
            for p in range(N_PROFILES)
            for k in range(N_AGENTS)
        }
        run.require(equilibria_stage(run), *stages.values())
        config = run.read_config()
        names = g.macro_region_names()
        focal = read_focal(run)["profiles"]
        e_f = float(config["epsilons"][-1])
        results = []
        for (p, k), single_run in stages.items():
            profile = focal[p]
            w_star, f_star = float(profile["welfare"][k]), float(profile["fraction"])
            e_w = float(config["epsilons"][k])
            front = single_front(single_run.folder, names[k])
            best = front.loc[front["welfare"].idxmax()]
            results.append(
                {
                    "profile": p,
                    "label": profile["label"],
                    "row": profile["row"],
                    "agent": k,
                    "region": names[k],
                    "w_star": w_star,
                    "f_star": f_star,
                    "e_w": e_w,
                    "e_f": e_f,
                    "verdict": verdict_of(
                        front["welfare"], front[g.FRACTION], w_star, f_star, e_w, e_f
                    ),
                    "n_points": len(front),
                    "highest_welfare_point": {
                        "welfare": float(best["welfare"]),
                        "fraction": float(best[g.FRACTION]),
                        "welfare_gain": float(best["welfare"] - w_star),
                        "welfare_gain_percent": float(
                            100 * (best["welfare"] - w_star) / abs(w_star)
                        ),
                        "fraction_change": float(best[g.FRACTION] - f_star),
                    },
                }
            )
        counts = {
            v: sum(r["verdict"] == v for r in results)
            for v in (PASS, FAIL, INCONCLUSIVE)
        }
        by_profile = {
            str(p): {
                v: sum(r["verdict"] == v for r in results if r["profile"] == p)
                for v in (PASS, FAIL, INCONCLUSIVE)
            }
            for p in range(N_PROFILES)
        }
        write_json(
            stage.folder / "verdicts.json",
            {
                "rule": "FAIL: a point with w >= w*, f <= f* and w > w* + e_w or "
                "f < f* - e_f; PASS: not FAIL and a point within e_w and e_f "
                "of (w*, f*); INCONCLUSIVE: neither. e_w, e_f: the joint "
                "run's epsilons",
                "counts": counts,
                "by_profile": by_profile,
                "verdicts": results,
            },
        )

    return run_stage(run, stage, body)
