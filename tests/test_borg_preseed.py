"""
Borg preseed (2026-12-18): every island starts from an initial population that holds
one full-abatement policy.

The unit tests use a fake solvers.moea.borg module; the MPI test runs a tiny pilot
under mpirun (skipped without it).
"""

import glob
import json
import os
import shutil
import subprocess
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from platypus import Problem, Real

import run_optimization as ro
from justice.util.moma_options import MomaOptions

REPO = Path(__file__).resolve().parent.parent
LENGTHS = (15, 15, 5)  # centers, radii, weights of one macro region


def _levers(n_macro=5, options=None):
    options = options or MomaOptions(rbf_radius_max=5.0)
    levers = []
    for m in range(n_macro):
        levers.extend(ro._macro_levers(m, *LENGTHS, options))
    return levers


def test_default_is_no_preseed_and_adds_no_borg_argument():
    assert MomaOptions().borg_preseed is None
    options = MomaOptions(borg_seed_mode="seed_plus_rank")
    assert ro._borg_algorithm_kwargs(ro.MMBorgMOEA, options, 66, levers=_levers()) == {
        "seed": 66
    }


def test_unknown_value_raises():
    with pytest.raises(ValueError):
        MomaOptions(borg_preseed="everything")
    assert MomaOptions.from_dict({"borg_preseed": "full_abatement"}).borg_preseed == (
        "full_abatement"
    )


@pytest.mark.parametrize("n_macro", [5, 1])
def test_full_abatement_vector(n_macro):
    levers = _levers(n_macro)
    options = MomaOptions(borg_preseed="full_abatement", rbf_radius_max=5.0)
    kwargs = ro._borg_algorithm_kwargs(ro.MMBorgMOEA, options, None, levers=levers)
    preseed = kwargs["preseed"]
    vector = np.array(preseed["vector"])
    lows, highs = np.array(preseed["lows"]), np.array(preseed["highs"])
    assert len(vector) == len(levers) == n_macro * sum(LENGTHS)
    assert np.all(vector >= lows) and np.all(vector <= highs)
    for value, lever in zip(vector, levers):
        if lever.name.startswith("radii"):
            assert value == 5.0
        elif lever.name.startswith("weights"):
            assert value == 1.0
        else:
            assert value == 0.0


def test_initial_set_has_two_capacity_members_seed_first_random_per_rank():
    levers = _levers()
    preseed = ro._preseed_policy(levers, "full_abatement")
    a = ro._initial_population(preseed, 100, 66)
    b = ro._initial_population(preseed, 100, 67)
    again = ro._initial_population(preseed, 100, 66)
    assert len(a) == len(b) == 200
    assert a[0] == b[0] == preseed["vector"]
    assert a == again  # reproducible per rank seed
    assert a[1:] != b[1:]  # different across ranks
    lows, highs = np.array(preseed["lows"]), np.array(preseed["highs"])
    assert np.all(np.array(a) >= lows) and np.all(np.array(a) <= highs)
    assert len({tuple(v) for v in a}) == 200


@pytest.fixture
def fake_borg(monkeypatch, tmp_path):
    calls = []

    class Borg:
        def __init__(self, *args):
            pass

        def setBounds(self, *bounds):
            pass

        def setEpsilons(self, *epsilons):
            pass

        def setInitialPopulation(self, vectors):
            calls.append(("initial_population", [list(v) for v in vectors]))

        def solveMPI(self, islands, maxEvaluations, runtime):
            calls.append(("solveMPI", islands))
            return None

    class Configuration:
        @staticmethod
        def setBorgLibrary(path=None):
            pass

        @staticmethod
        def startMPI():
            calls.append(("startMPI",))

        @staticmethod
        def stopMPI():
            pass

        @staticmethod
        def seed(value=None):
            calls.append(("seed", value))

    module = types.ModuleType("solvers.moea.borg")
    module.Borg, module.Configuration = Borg, Configuration
    monkeypatch.setitem(sys.modules, "solvers.moea.borg", module)
    monkeypatch.setenv("BORG_RUNTIME_DIR", str(tmp_path))
    for name in ["OMPI_COMM_WORLD_RANK", "PMI_RANK", "SLURM_PROCID", "MPI_RANK"]:
        monkeypatch.delenv(name, raising=False)
    return calls


def _problem(n=6):
    problem = Problem(n, 2)
    problem.types[:] = Real(0.0, 1.0)
    problem.directions[:] = Problem.MINIMIZE
    problem.function = lambda x: [x[0], x[1]]
    return problem


@pytest.mark.parametrize("algorithm_class", [ro.MMBorgMOEA, ro.MSBorgMOEA])
def test_without_preseed_no_initial_population_is_set(algorithm_class, fake_borg):
    algorithm_class(_problem(), epsilons=[0.01, 0.01], seed=66).run(100)
    assert not [c for c in fake_borg if c[0] == "initial_population"]


def test_with_preseed_the_population_is_set_after_seeding_before_solving(
    fake_borg, monkeypatch
):
    monkeypatch.setenv("PMI_RANK", "3")
    n = 6
    preseed = {"vector": [0.5] * n, "lows": [0.0] * n, "highs": [1.0] * n}
    ro.MMBorgMOEA(
        _problem(n), epsilons=[0.01, 0.01], seed=66, preseed=preseed, population_size=7
    ).run(100)
    names = [c[0] for c in fake_borg]
    assert (
        names.index("startMPI")
        < names.index("seed")
        < names.index("initial_population")
        < names.index("solveMPI")
    )
    vectors = [c for c in fake_borg if c[0] == "initial_population"][0][1]
    # reversed: Borg's queue is a stack, so the seed policy is evaluated first
    assert len(vectors) == 14 and vectors[-1] == [0.5] * n
    assert vectors[::-1] == ro._initial_population(preseed, 7, 69)


def test_preseed_seeds_list_semantics():
    levers = _levers()

    def kwargs(options, seed, single=False):
        return ro._borg_algorithm_kwargs(
            ro.MMBorgMOEA, options, seed, levers=levers, single_agent=single
        )

    only = MomaOptions(borg_preseed="full_abatement", borg_preseed_seeds=[555])
    assert "preseed" not in kwargs(only, 66)
    assert "preseed" in kwargs(only, 555)
    assert "preseed" in kwargs(only, 66, single=True)  # single-agent: always
    everyone = MomaOptions(borg_preseed="full_abatement")
    assert everyone.borg_preseed_seeds is None
    assert "preseed" in kwargs(everyone, 66) and "preseed" in kwargs(everyone, 555)
    off = MomaOptions(borg_preseed_seeds=[555])
    assert "preseed" not in kwargs(off, 555)
    assert "preseed" not in kwargs(off, 555, single=True)


@pytest.mark.parametrize("bad", ["555", [1.5], [True], [None], 555])
def test_preseed_seeds_must_be_ints(bad):
    with pytest.raises(ValueError):
        MomaOptions(borg_preseed="full_abatement", borg_preseed_seeds=bad)


def test_game_files_seed_555_preseeded_66_random():
    from analysis.moma_pipeline import game as g

    for name in ["g0r", "g1s", "g1d"]:
        config = json.loads((REPO / f"analysis/games/{name}.json").read_text())
        g.check_game(config)
        options = MomaOptions.from_config(config)
        assert options.borg_preseed_seeds == [555]
        assert options.preseeds_run(555) and not options.preseeds_run(66)
        assert options.preseeds_run(66, single_agent=True)
        assert config["consumption_max"] == 70
    config["moma_options"]["borg_preseed_seeds"] = [7]
    with pytest.raises(Exception):
        g.check_game(config)


# ------------------------------------------------------------------ MPI check
MPIRUN = shutil.which("mpirun")


@pytest.mark.skipif(MPIRUN is None, reason="mpirun is not installed")
def test_mpi_pilot_starts_every_island_from_the_seed_policy(tmp_path):
    from analysis.moma_pipeline import game as g

    config = json.loads((REPO / "analysis/games/g0r.json").read_text())
    assert config["moma_options"]["borg_preseed"] == "full_abatement"
    assert config["consumption_max"] == 70
    config["climate_ensemble_members"] = config["climate_ensemble_members"][:2]
    config["game"].update(
        islands=2, nfe_per_island=300, pilot_nfe_per_island=300, seeds=[555]
    )
    game_file = tmp_path / "game.json"
    game_file.write_text(json.dumps(config))
    run = tmp_path / "run"
    env = {
        **os.environ,
        "OMPI_ALLOW_RUN_AS_ROOT": "1",
        "OMPI_ALLOW_RUN_AS_ROOT_CONFIRM": "1",
    }

    def cli(*args, mpi=False):
        command = [sys.executable, "-m", "analysis.moma_pipeline", *args]
        if mpi:
            command = [MPIRUN, "--oversubscribe", "-np", "7", *command]
        done = subprocess.run(
            command, cwd=REPO, env=env, capture_output=True, text=True, timeout=1500
        )
        assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-2000:]

    cli("prepilot", "--game", str(game_file), "--run", str(run), "--n-policies", "4")
    cli(
        *["pilot", "--run", str(run), "--nfe", "300", "--log-evaluations"],
        mpi=True,
    )

    names, lows, highs = g.levers(config)
    levers = [ro.RealParameter(n, lo, hi) for n, lo, hi in zip(names, lows, highs)]
    seed = np.array(ro._preseed_policy(levers, "full_abatement")["vector"])

    # per island: its ranks' logs merged in time order; the seed policy is among
    # the first evaluations
    found = {}
    for island in (0, 1):
        files = glob.glob(f"{run}/01_pilot/evaluations/island_{island}_rank_*.txt")
        assert files
        rows = np.vstack([np.loadtxt(f, ndmin=2) for f in files])
        rows = rows[np.argsort(rows[:, 0], kind="stable")]
        hits = [
            i for i, r in enumerate(rows) if np.allclose(r[1:], seed, rtol=0, atol=1e-12)
        ]
        assert hits, f"island {island} never evaluated the seed policy"
        found[island] = hits[0]
        assert hits[0] < 10  # Borg's queue is a stack: the seed goes out first
    print("seed policy first evaluated at", found)

    archive = g.read_archive(run / "01_pilot" / "final_archive.csv")
    alone = g.evaluate(config, pd.DataFrame([seed], columns=names))
    best_alone = float(alone["fraction_above_threshold"].iloc[0])
    assert archive["fraction_above_threshold"].min() <= best_alone + 1e-12
