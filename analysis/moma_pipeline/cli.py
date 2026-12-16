"""
Command line of the MOMA pipeline: one subcommand per stage.

    python -m analysis.moma_pipeline prepilot --game analysis/games/g0.json --run RUN
    mpirun ... python -m analysis.moma_pipeline pilot --run RUN \
        --nfe 20000 --max-time-hours 1
    python -m analysis.moma_pipeline epsilons --run RUN
    python -m analysis.moma_pipeline seeds --game analysis/games/g0.json
    mpirun ... python -m analysis.moma_pipeline joint --run RUN --seed 66 \
        --nfe 200000 --max-time-hours 8

Run from anywhere: paths are resolved first, then the command works from the
repository root (the model reads data/input relative to it). Exit code 0: done or
skipped; 3: NEEDS_DECISION; anything else: failed.
"""

from __future__ import annotations

import argparse
import os
import sys
from collections.abc import Sequence
from pathlib import Path

from analysis.moma_pipeline.runfolder import (
    EXIT_FAILED,
    REPO_ROOT,
    StageFailed,
)

OPTIMIZERS = ["MMBorgMOEA", "MSBorgMOEA", "EpsNSGAII"]
SNAPSHOT_EVERY = 1000  # evaluations between Borg runtime snapshots (Borg: 100)


def _path(value: str) -> Path:
    return Path(value).expanduser().resolve()


def _add_optimizer_arguments(parser: argparse.ArgumentParser, nfe_help: str) -> None:
    parser.add_argument("--nfe", type=int, default=None, help=nfe_help)
    parser.add_argument(
        "--max-time-hours",
        type=float,
        default=None,
        help="Borg's own wall-clock limit (solveMPI maxTime); keep it "
        "well under the job's walltime",
    )
    parser.add_argument(
        "--optimizer",
        choices=OPTIMIZERS,
        default="MMBorgMOEA",
        help="EpsNSGAII runs serially, for tests",
    )
    parser.add_argument("--population-size", type=int, default=100)
    parser.add_argument(
        "--snapshot-every",
        type=int,
        default=SNAPSHOT_EVERY,
        help="evaluations between Borg's runtime snapshots, if the "
        "library exports BORG_Algorithm_output_frequency "
        "(0: keep Borg's default of 100)",
    )
    parser.add_argument(
        "--log-evaluations",
        action="store_true",
        help="log every evaluation per rank under evaluations/ (for the seeding check)",
    )


def _settings(args: argparse.Namespace) -> dict:
    return {
        "optimizer": args.optimizer,
        "population_size": args.population_size,
        "max_time_hours": args.max_time_hours,
        "output_frequency": args.snapshot_every or None,
        "log_evaluations": bool(args.log_evaluations),
    }


def parser() -> argparse.ArgumentParser:
    top = argparse.ArgumentParser(
        prog="python -m analysis.moma_pipeline", description=__doc__.split("\n\n")[0]
    )
    stages = top.add_subparsers(dest="stage", required=True)

    p = stages.add_parser(
        "prepilot",
        help="random policies -> pilot epsilons; creates config.json and manifest.json",
    )
    p.add_argument("--game", type=_path, required=True)
    p.add_argument("--run", type=_path, required=True)
    p.add_argument("--n-policies", type=int, default=100)

    p = stages.add_parser("pilot", help="joint optimization with the pilot epsilons")
    p.add_argument("--run", type=_path, required=True)
    _add_optimizer_arguments(
        p, "evaluations per island (default: the game's pilot_nfe_per_island)"
    )

    p = stages.add_parser("epsilons", help="final epsilons from the pilot front")
    p.add_argument("--run", type=_path, required=True)

    p = stages.add_parser("seeds", help="print the seeds of a game")
    p.add_argument("--game", type=_path, required=True)

    p = stages.add_parser("joint", help="joint optimization, one seed")
    p.add_argument("--run", type=_path, required=True)
    p.add_argument("--seed", type=int, required=True)
    _add_optimizer_arguments(
        p, "evaluations per island (default: the game's nfe_per_island)"
    )

    p = stages.add_parser(
        "candidates",
        help="the five candidates (exit 3 if no coarse filter leaves five)",
    )
    p.add_argument("--run", type=_path, required=True)
    p.add_argument(
        "--rows",
        type=int,
        nargs=5,
        default=None,
        metavar="ROW",
        help="five rows of 02_reference/front.csv (0-based) to take instead of a "
        "coarse filter, for example after NEEDS_DECISION; remove DONE.candidates "
        "first to change a finished choice",
    )

    for name, text in [
        ("reference", "merge the final archives: front and reference set"),
        ("equilibria", "Pareto-Nash set, focal profiles, indicators I1 to I4"),
        ("convergence", "hypervolume curves (a stub for now)"),
        ("bundle", "tar the files under 5 MB of the run folder"),
    ]:
        p = stages.add_parser(name, help=text)
        p.add_argument("--run", type=_path, required=True)

    p = stages.add_parser(
        "single",
        help="single-agent run: one region free, the others at a focal profile",
    )
    p.add_argument("--run", type=_path, required=True)
    p.add_argument(
        "--profile",
        type=int,
        required=True,
        choices=range(3),
        help="0 uniform, 1 lowest fraction, 2 highest fraction",
    )
    p.add_argument(
        "--agent",
        type=int,
        required=True,
        choices=range(5),
        help="the free macro region, in the order of R5_regions.json",
    )
    _add_optimizer_arguments(p, "evaluations per island")

    p = stages.add_parser("verdict", help="deviation test of the focal profiles")
    p.add_argument("--run", type=_path, required=True)

    p = stages.add_parser(
        "reevaluate", help="focal profiles on all 1001 members (and the payoff table)"
    )
    p.add_argument("--run", type=_path, required=True)
    p.add_argument(
        "--workers",
        type=int,
        default=30,
        help="processes for --payoff, about 6 GB each (default 30)",
    )
    p.add_argument(
        "--payoff",
        action="store_true",
        help="also the payoff table on all members and its Pareto-Nash set (X3)",
    )

    p = stages.add_parser("payoff", help="payoff table of the 5^5 profiles")
    p.add_argument("--run", type=_path, required=True)
    p.add_argument(
        "--workers",
        type=int,
        required=True,
        help="worker processes; always give it, since cpu_count() sees the whole node",
    )
    p.add_argument("--chunksize", type=int, default=8)
    return top


def run(args: argparse.Namespace) -> int:
    from analysis.moma_pipeline import game as g
    from analysis.moma_pipeline import optimization as opt

    if args.stage == "seeds":
        print(" ".join(str(s) for s in g.check_game(g.load_game(args.game))["seeds"]))
        return 0
    if args.stage == "prepilot":
        return opt.prepilot(args.game, args.run, n_policies=args.n_policies)
    if args.stage == "pilot":
        return opt.pilot(args.run, args.nfe, _settings(args))
    if args.stage == "epsilons":
        return opt.epsilons(args.run)
    if args.stage == "joint":
        return opt.joint(args.run, args.seed, args.nfe, _settings(args))

    from analysis.moma_pipeline import postprocess as post
    from analysis.moma_pipeline import single as sa

    if args.stage == "single":
        if args.nfe is None:
            raise StageFailed("single needs --nfe (evaluations per island)")
        return sa.single(args.run, args.profile, args.agent, args.nfe, _settings(args))
    if args.stage == "verdict":
        return sa.verdict(args.run)
    if args.stage == "reevaluate":
        from analysis.moma_pipeline import reevaluate as re

        return re.reevaluate(args.run, args.workers, payoff=args.payoff)

    if args.stage == "payoff":
        return post.payoff(args.run, args.workers, chunksize=args.chunksize)
    if args.stage == "candidates":
        return post.candidates(args.run, rows=args.rows)
    stages = {
        "reference": post.reference,
        "equilibria": post.equilibria,
        "convergence": post.convergence,
        "bundle": post.bundle,
    }
    return stages[args.stage](args.run)


def main(argv: Sequence[str] | None = None) -> int:
    args = parser().parse_args(argv)
    os.chdir(REPO_ROOT)
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    try:
        return run(args)
    except StageFailed as error:
        print(f"error: {error}", file=sys.stderr, flush=True)
        return EXIT_FAILED
