"""
The stages after the joint optimization: reference, candidates, payoff, equilibria,
convergence (a stub for now) and bundle. They call the functions of
MOMA_reproduction.ipynb (cells 3, 9, 11, 13): solvers.convergence.pareto.eps_sort
(through analysis/pilot_epsilons.py), justice/util/pareto_nash_search.py and
justice/util/pareto_nash_simulate.py.
"""

from __future__ import annotations

import tarfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from analysis import pilot_epsilons as pe
from analysis.moma_pipeline import game as g
from analysis.moma_pipeline.optimization import joint_seeds, joint_stage
from analysis.moma_pipeline.runfolder import (
    NeedsDecision,
    RunFolder,
    Stage,
    StageFailed,
    log,
    read_json,
    run_stage,
    write_json,
)

REFERENCE_DIR = "03_reference"
GAME_DIR = "04_game"
CONVERGENCE_DIR = "07_convergence"
FRONT = "front.csv"
REFERENCE_SET = "reference_set.csv"
CANDIDATES = "candidates.csv"
PAYOFF = "payoff_table.csv"
PARETO_NASH = "pareto_nash.csv"
FOCAL = "focal_profiles.json"
SIMULATIONS = "simulations"

REFERENCE_WELFARE_DIVISOR = 10  # reference set: one tenth of the welfare epsilons
REFERENCE_FRACTION_EPSILON = 0.001
N_ACTIONS = 5
N_AGENTS = 5
ACTIONS = [f"a{i}" for i in range(N_AGENTS)]
WELFARE_COLS = [f"welfare_{i}" for i in range(N_AGENTS)]
FRACTION = g.FRACTION
FRACTION_LEVEL = 0.5  # indicator I2: equilibria with a fraction below this
SHARE_YEARS = (2025, 2100)  # indicator I3: abatement cost share, mean over these years
BUNDLE_MAX_BYTES = 5 * 1024 * 1024
FOCAL_LABELS = ("uniform", "lowest_fraction", "highest_fraction")


def reference_stage(run: RunFolder) -> Stage:
    return run.stage("reference", REFERENCE_DIR)


def candidates_stage(run: RunFolder) -> Stage:
    return run.stage(
        "candidates",
        REFERENCE_DIR,
        marker="DONE.candidates",
        outputs=[CANDIDATES, "filter.json"],
    )


def payoff_stage(run: RunFolder) -> Stage:
    return run.stage("payoff", GAME_DIR)


def equilibria_stage(run: RunFolder) -> Stage:
    return run.stage(
        "equilibria",
        GAME_DIR,
        marker="DONE.equilibria",
        outputs=[PARETO_NASH, FOCAL, "indicators.json", SIMULATIONS],
    )


def convergence_stage(run: RunFolder) -> Stage:
    return run.stage("convergence", CONVERGENCE_DIR)


def bundle_stage(run: RunFolder) -> Stage:
    name = run.game["name"]
    return run.stage(
        "bundle", ".", marker="DONE.bundle", outputs=[f"results_{name}.tar.gz"]
    )


# --------------------------------------------------------------------------------
# reference
# --------------------------------------------------------------------------------
def reference(run_path: Path) -> int:
    """Merge the final archives of all seeds and islands; front at the run's
    epsilons, reference set at one tenth of the welfare epsilons and 0.001."""
    run = RunFolder(run_path)
    stage = reference_stage(run)

    def body() -> None:
        seeds = joint_seeds(run)
        run.require(*[joint_stage(run, seed) for seed in seeds])
        epsilons = list(run.read_config()["epsilons"])
        parts, sources = [], {}
        for seed in seeds:
            for source, archive in g.final_archives(joint_stage(run, seed).folder):
                parts.append(archive.assign(seed=seed, source=source))
                sources[f"seed_{seed}/{source}"] = len(archive)
        merged = pd.concat(parts, ignore_index=True)
        values = merged[g.OBJECTIVES].to_numpy(float)
        reference_epsilons = [e / REFERENCE_WELFARE_DIVISOR for e in epsilons[:-1]]
        reference_epsilons.append(REFERENCE_FRACTION_EPSILON)
        log(stage.key, f"sorting {len(merged)} solutions")
        front = merged.iloc[pe.nondominated(values, epsilons)]
        reference_set = merged.iloc[pe.nondominated(values, reference_epsilons)]
        front.to_csv(stage.folder / FRONT, index=False)
        reference_set.to_csv(stage.folder / REFERENCE_SET, index=False)
        write_json(
            stage.folder / "reference.json",
            {
                "seeds": seeds,
                "archives": sources,
                "n_merged": len(merged),
                "epsilons": epsilons,
                "front_size": len(front),
                "reference_epsilons": reference_epsilons,
                "reference_set_size": len(reference_set),
            },
        )
        log(stage.key, f"front {len(front)}, reference set {len(reference_set)}")

    return run_stage(run, stage, body)


# --------------------------------------------------------------------------------
# candidates
# --------------------------------------------------------------------------------
def coarse_filter_grid(front_values: np.ndarray) -> pd.DataFrame:
    """The coarse filters of notebook section 1b (pilot_epsilons.coarse_filters) on
    the whole grid: per welfare share and fraction step, the epsilons and the rows
    of the front that remain."""
    ranges = front_values[:, :-1].max(axis=0) - front_values[:, :-1].min(axis=0)
    cells = []
    for share in pe.COARSE_WELFARE_SHARES:
        for step in pe.COARSE_FRACTION_EPSILONS:
            epsilons = [float(r * share) for r in ranges] + [float(step)]
            rows = pe.nondominated(front_values, epsilons)
            cells.append(
                {
                    "welfare_share": float(share),
                    "fraction_epsilon": float(step),
                    "count": len(rows),
                    "epsilons": epsilons,
                    "rows": rows.tolist(),
                }
            )
    return pd.DataFrame(cells)


def choose_filter(grid: pd.DataFrame) -> Mapping[str, Any] | None:
    """Among the filters that leave exactly five policies, the smallest welfare
    share, then the smallest fraction step; None if there is none."""
    five = grid[grid["count"] == N_ACTIONS]
    if five.empty:
        return None
    return five.sort_values(["welfare_share", "fraction_epsilon"]).iloc[0].to_dict()


def chosen_rows(front_size: int, rows: Sequence[int]) -> dict[str, Any]:
    """Five rows of the front named by hand (candidates --rows), as a chosen filter."""
    rows = [int(r) for r in rows]
    if len(rows) != N_ACTIONS or len(set(rows)) != N_ACTIONS:
        raise StageFailed(f"--rows needs {N_ACTIONS} different front rows, got {rows}")
    if not all(0 <= r < front_size for r in rows):
        raise StageFailed(f"--rows {rows}: the front has rows 0 to {front_size - 1}")
    return {
        "welfare_share": None,
        "fraction_epsilon": None,
        "epsilons": None,
        "rows": rows,
        "by_hand": True,
    }


def candidates(run_path: Path, rows: Sequence[int] | None = None) -> int:
    run = RunFolder(run_path)
    stage = candidates_stage(run)

    def body() -> None:
        run.require(reference_stage(run))
        front = g.read_archive(stage.folder / FRONT)
        grid = coarse_filter_grid(front[g.OBJECTIVES].to_numpy(float))
        chosen = (
            choose_filter(grid) if rows is None else chosen_rows(len(front), rows)
        )
        counts = grid.pivot(
            index="welfare_share", columns="fraction_epsilon", values="count"
        )
        record = {
            "rule": "coarse filters of pilot_epsilons.coarse_filters on the front; "
            "among those leaving exactly five policies, the smallest welfare "
            "share, then the smallest fraction step",
            "front_size": len(front),
            "n_filters_with_five": int((grid["count"] == N_ACTIONS).sum()),
            "grid_counts": {
                f"{share:.2f}": {f"{step:.2f}": int(n) for step, n in row.items()}
                for share, row in counts.iterrows()
            },
        }
        if chosen is None:
            write_json(stage.folder / "filter.json", {**record, "chosen": None})
            counts.to_csv(stage.folder / "filter_grid.csv")
            raise NeedsDecision(
                "no coarse filter leaves exactly five policies on the front "
                f"({len(front)} policies); see {stage.folder / 'filter_grid.csv'}"
            )
        if rows is None:
            chosen = {
                key: chosen[key]
                for key in ["welfare_share", "fraction_epsilon", "epsilons", "rows"]
            }
            how = f"filter {chosen['welfare_share']}, {chosen['fraction_epsilon']}"
        else:
            how = "rows named with --rows"
        write_json(stage.folder / "filter.json", {**record, "chosen": chosen})
        front.iloc[chosen["rows"]].to_csv(stage.folder / CANDIDATES, index=False)
        log(stage.key, f"{how}: front rows {chosen['rows']}")

    arguments = {} if rows is None else {"rows": [int(r) for r in rows]}
    return run_stage(run, stage, body, arguments=arguments)


# --------------------------------------------------------------------------------
# payoff
# --------------------------------------------------------------------------------
def sort_payoff_rows(path: Path) -> None:
    """Sort the payoff table by profile (a0, ..., a4), keeping every line as it was
    written: run_5pow5_payoff_table writes the rows in the order the workers
    finish, so this makes the table, and the row numbers of the equilibria,
    the same for the same inputs."""
    header, *lines = Path(path).read_text().splitlines()
    lines.sort(key=lambda line: tuple(int(v) for v in line.split(",")[:N_AGENTS]))
    Path(path).write_text("\n".join([header, *lines]) + "\n")


def payoff(run_path: Path, workers: int, chunksize: int = 8) -> int:
    from justice.util.pareto_nash_search import run_5pow5_payoff_table

    run = RunFolder(run_path)
    stage = payoff_stage(run)

    def body() -> None:
        run.require(candidates_stage(run))
        out = stage.folder / PAYOFF
        run_5pow5_payoff_table(
            policy_csv_path=str(candidates_stage(run).folder / CANDIDATES),
            config_path=str(run.config_path),
            out_csv_path=str(out),
            scenario=g.SCENARIO,
            mapping_base_path=g.MAPPING_BASE_PATH,
            n_workers=int(workers),
            chunksize=chunksize,
        )
        sort_payoff_rows(out)
        n_rows = len(pd.read_csv(out))
        if n_rows != N_ACTIONS**N_AGENTS:
            raise StageFailed(f"{out} has {n_rows} profiles, not {N_ACTIONS**N_AGENTS}")

    return run_stage(
        run, stage, body, arguments={"workers": int(workers), "chunksize": chunksize}
    )


# --------------------------------------------------------------------------------
# equilibria
# --------------------------------------------------------------------------------
def pareto_nash_table(payoff_csv: Path) -> pd.DataFrame:
    """pareto_nash_set and undominated_equilibria (notebook section 2b), with the
    equilibria numbered 0, 1, ... in payoff-table order (the rows of
    pareto_nash.csv, which the focal profiles and the single-agent runs refer to)
    and their row in the payoff table as the column payoff_row."""
    from justice.util.pareto_nash_search import pareto_nash_set, undominated_equilibria

    pn = pareto_nash_set(
        payoff_csv_path=str(payoff_csv), fraction_col=FRACTION, minimize_fraction=True
    )
    pn["payoff_row"] = pn.index
    pn = pn.reset_index(drop=True)
    pn["is_undominated_equilibrium"] = undominated_equilibria(
        pn, fraction_col=FRACTION, minimize_fraction=True
    )
    return pn


def focal_profiles(pn: pd.DataFrame) -> dict:
    """The focal profiles among the undominated equilibria (notebook section 2b),
    in the order of --profile: 0 the profile in which all regions play the same
    candidate (lowest fraction if several; if none, the equilibrium nearest the
    median fraction, lowest row first, and uniform_in_pn_star = 0), 1 the lowest
    fraction, 2 the highest fraction. Ties go to the lowest row."""
    undominated = pn[pn["is_undominated_equilibrium"]]
    if undominated.empty:
        raise StageFailed("no undominated equilibrium")
    fraction = undominated[FRACTION]
    uniform = undominated[undominated[ACTIONS].nunique(axis=1) == 1]
    if len(uniform):
        first = int(uniform[FRACTION].idxmin())
        first_rule = "uniform profile" + (
            " (lowest fraction of several)" if len(uniform) > 1 else ""
        )
    else:
        distance = (fraction - float(np.median(fraction))).abs()
        first = int(distance[distance == distance.min()].index.min())
        first_rule = "no uniform profile: the equilibrium nearest the median fraction"
    rows = [first, int(fraction.idxmin()), int(fraction.idxmax())]
    rules = [first_rule, "lowest fraction", "highest fraction"]
    profiles = []
    for index, (row, label, rule) in enumerate(
        zip(rows, FOCAL_LABELS, rules, strict=True)
    ):
        profile = pn.loc[row]
        profiles.append(
            {
                "profile": index,
                "label": label,
                "rule": rule,
                "row": row,
                "payoff_row": int(profile["payoff_row"])
                if "payoff_row" in pn
                else None,
                "actions": [int(profile[a]) for a in ACTIONS],
                "welfare": [float(profile[w]) for w in WELFARE_COLS],
                "fraction": float(profile[FRACTION]),
            }
        )
    return {
        "profiles": profiles,
        "uniform_in_pn_star": int(len(uniform) > 0),
        "n_uniform_in_pn_star": len(uniform),
    }


def game_indicators(payoff: pd.DataFrame, pn: pd.DataFrame) -> dict:
    """Indicators I1, I2 and I4 (I3 needs simulations, see abatement_shares)."""
    undominated = pn[pn["is_undominated_equilibrium"]]
    fraction = undominated[FRACTION].to_numpy(float)
    in_pn = {tuple(int(v) for v in row) for row in pn[ACTIONS].to_numpy()}
    in_star = {tuple(int(v) for v in row) for row in undominated[ACTIONS].to_numpy()}
    return {
        "I1": {
            "profiles": len(payoff),
            "pareto_nash": len(pn),
            "undominated": len(undominated),
        },
        "I2": {
            "min_fraction": float(fraction.min()),
            "median_fraction": float(np.median(fraction)),
            "max_fraction": float(fraction.max()),
            f"below_{FRACTION_LEVEL}": int((fraction < FRACTION_LEVEL).sum()),
        },
        "I4": {
            "uniform_profiles": [
                {
                    "candidate": k,
                    "pareto_nash": (k,) * N_AGENTS in in_pn,
                    "undominated": (k,) * N_AGENTS in in_star,
                }
                for k in range(N_ACTIONS)
            ]
        },
    }


def abatement_shares(
    datasets: Mapping[str, np.ndarray], region_to_macro: np.ndarray, year_indices: slice
) -> np.ndarray:
    """Abatement cost as a share of gross output per macro region: the sum over its
    regions of abatement_cost over the sum of gross_economic_output, mean over the
    years and the SOWs."""
    from justice.util.regional_configuration import aggregate_by_macro_region

    cost = aggregate_by_macro_region(
        datasets["abatement_cost"][:, year_indices, :], region_to_macro
    )
    output = aggregate_by_macro_region(
        datasets["gross_economic_output"][:, year_indices, :], region_to_macro
    )
    return (cost / output).mean(axis=(1, 2))


def capacity_based(shares: Sequence[float], names: Sequence[str]) -> bool:
    """R5OECD's share is the highest or second highest of the five, and R5MAF's the
    lowest or second lowest."""
    order = list(np.argsort(-np.asarray(shares), kind="stable"))
    rank = {names[i]: position for position, i in enumerate(order)}
    return rank["R5OECD"] <= 1 and rank["R5MAF"] >= len(names) - 2


def equilibria(run_path: Path) -> int:
    from justice.util.pareto_nash_simulate import (
        NashProfileSimulator,
        build_policy_bank_from_5row_csv,
        simulate_nash_profiles_by_row_index,
    )

    run = RunFolder(run_path)
    stage = equilibria_stage(run)

    def body() -> None:
        run.require(payoff_stage(run))
        payoff_csv = stage.folder / PAYOFF
        candidates_csv = candidates_stage(run).folder / CANDIDATES
        payoff_table = pd.read_csv(payoff_csv)
        pn = pareto_nash_table(payoff_csv)
        focal = focal_profiles(pn)
        indicators = game_indicators(payoff_table, pn)
        pn.to_csv(stage.folder / PARETO_NASH, index=False)
        write_json(stage.folder / FOCAL, focal)

        # I3: every undominated equilibrium simulated on the config's members
        g.reset_models()
        bank, config = build_policy_bank_from_5row_csv(
            str(candidates_csv), str(run.config_path), n_agents=N_AGENTS
        )
        simulator = NashProfileSimulator(
            policy_bank=bank,
            config=config,
            scenario=g.SCENARIO,
            mapping_base_path=g.MAPPING_BASE_PATH,
        )
        names = list(simulator.macro_region_names)
        first, last = (
            simulator.time_horizon.year_to_timestep(year=y, timestep=simulator.timestep)
            for y in SHARE_YEARS
        )
        years = slice(first, last + 1)  # 2025 to 2100, both included
        undominated = pn[pn["is_undominated_equilibrium"]]
        log(stage.key, f"simulating {len(undominated)} undominated equilibria")
        per_equilibrium = []
        for row, profile in undominated.iterrows():
            actions = tuple(int(profile[a]) for a in ACTIONS)
            _, datasets = simulator.simulate(actions)
            shares = abatement_shares(datasets, simulator.region_to_macro, years)
            per_equilibrium.append(
                {
                    "row": int(row),
                    "actions": list(actions),
                    "shares": dict(zip(names, shares.tolist(), strict=True)),
                    "capacity_based": capacity_based(shares, names),
                }
            )
        indicators["I3"] = {
            "definition": "abatement cost / gross output per macro region, mean "
            f"over {SHARE_YEARS[0]} to {SHARE_YEARS[1]} and the SOWs",
            "n_capacity_based": sum(e["capacity_based"] for e in per_equilibrium),
            "n_undominated": len(per_equilibrium),
            "equilibria": per_equilibrium,
        }
        indicators["focal_rows"] = [p["row"] for p in focal["profiles"]]
        indicators["uniform_in_pn_star"] = focal["uniform_in_pn_star"]
        write_json(stage.folder / "indicators.json", indicators)

        # the focal profiles, simulated and saved as notebook section 3 expects
        g.reset_models()
        simulate_nash_profiles_by_row_index(
            nash_profiles_csv=str(stage.folder / PARETO_NASH),
            policy_5row_csv=str(candidates_csv),
            config_path=str(run.config_path),
            out_dir=str(stage.folder / SIMULATIONS),
            selected_profile_indices=sorted(set(indicators["focal_rows"])),
            scenario=g.SCENARIO,
            mapping_base_path=g.MAPPING_BASE_PATH,
        )

    return run_stage(run, stage, body)


# --------------------------------------------------------------------------------
# convergence (stub) and bundle
# --------------------------------------------------------------------------------
def convergence(run_path: Path) -> int:
    """For now only marks the stage DONE; the hypervolume curves come in January.
    It must not delete the island snapshots, which they need."""
    run = RunFolder(run_path)
    stage = convergence_stage(run)
    return run_stage(
        run,
        stage,
        lambda: write_json(
            stage.folder / "README.json",
            {
                "note": "stub: the hypervolume curves are computed later; the island "
                "snapshots under 02_joint and 06_single are kept for them"
            },
        ),
    )


def bundle(run_path: Path) -> int:
    """Tar every file under 5 MB of the run folder into results_<game>.tar.gz.
    Always rebuilt, since later stages (the single-agent array) add files."""
    run = RunFolder(run_path)
    stage = bundle_stage(run)
    stage.done_path.unlink(missing_ok=True)
    target = run.path / f"results_{run.game['name']}.tar.gz"

    def body() -> None:
        skipped = []
        files = sorted(p for p in run.path.rglob("*") if p.is_file())
        with tarfile.open(target, "w:gz") as tar:
            for path in files:
                if path == target or path.name.endswith(".lock"):
                    continue
                if path.stat().st_size >= BUNDLE_MAX_BYTES:
                    skipped.append(str(path.relative_to(run.path)))
                    continue
                tar.add(
                    path, arcname=str(Path(run.path.name) / path.relative_to(run.path))
                )
        log(stage.key, f"{target} ({len(skipped)} files of 5 MB or more left out)")

    return run_stage(run, stage, body)


def read_focal(run: RunFolder) -> dict:
    return read_json(equilibria_stage(run).folder / FOCAL)
