"""
Fix 5: Borg seeding.

MSBorgMOEA and MMBorgMOEA never seeded the parallel Borg library, so the run seed
only named files and folders. With a seed, every MPI rank now seeds its library
with seed + rank, after the MPI startup and right before solveMPI, and rank 0
records the seeds. MOMA opts in through MomaOptions.borg_seed_mode; without it
(and in the NU runs) Borg seeds itself as in v1.1.0.

These tests need neither the Borg library nor MPI: a fake solvers.moea.borg module
records the calls.
"""

import ctypes
import importlib
import json
import sys
import types

import pytest
from platypus import Problem, Real

import run_optimization as ro
from justice.util.moma_options import MomaOptions

RANK_VARIABLES = ["OMPI_COMM_WORLD_RANK", "PMI_RANK", "SLURM_PROCID", "MPI_RANK"]
SIZE_VARIABLES = ["OMPI_COMM_WORLD_SIZE", "PMI_SIZE", "SLURM_NTASKS", "MPI_SIZE"]


@pytest.fixture
def fake_borg(monkeypatch, tmp_path):
    """A fake solvers.moea.borg that records the calls in order."""
    calls = []

    class Borg:
        def __init__(self, *args):
            pass

        def setBounds(self, *bounds):
            pass

        def setEpsilons(self, *epsilons):
            pass

        def solveMPI(self, islands, maxEvaluations, runtime):
            calls.append(("solveMPI", islands))
            return None

    class Configuration:
        @staticmethod
        def setBorgLibrary(path=None):
            calls.append(("setBorgLibrary",))

        @staticmethod
        def startMPI():
            calls.append(("startMPI",))

        @staticmethod
        def stopMPI():
            calls.append(("stopMPI",))

        @staticmethod
        def seed(value=None):
            calls.append(("seed", value))

    module = types.ModuleType("solvers.moea.borg")
    module.Borg, module.Configuration = Borg, Configuration
    monkeypatch.setitem(sys.modules, "solvers.moea.borg", module)
    monkeypatch.setenv("BORG_RUNTIME_DIR", str(tmp_path))
    return calls


def _set_rank(monkeypatch, rank, size=None):
    for name in RANK_VARIABLES + SIZE_VARIABLES:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("PMI_RANK", str(rank))
    if size is not None:
        monkeypatch.setenv("PMI_SIZE", str(size))


def _problem():
    problem = Problem(2, 2)
    problem.types[:] = Real(0.0, 1.0)
    problem.directions[:] = Problem.MINIMIZE
    problem.function = lambda x: [x[0], x[1]]
    return problem


@pytest.mark.parametrize("algorithm_class", [ro.MMBorgMOEA, ro.MSBorgMOEA])
def test_each_rank_is_seeded_with_seed_plus_rank_before_solving(
    algorithm_class, fake_borg, monkeypatch
):
    _set_rank(monkeypatch, rank=3)
    algorithm_class(_problem(), epsilons=[0.01, 0.01], seed=66).run(100)
    names = [c[0] for c in fake_borg]
    assert ("seed", 69) in fake_borg
    assert names.index("startMPI") < names.index("seed") < names.index("solveMPI")


@pytest.mark.parametrize("algorithm_class", [ro.MMBorgMOEA, ro.MSBorgMOEA])
def test_without_a_seed_borg_seeds_itself(algorithm_class, fake_borg, monkeypatch):
    """The v1.1.0 behavior, which the NU runs keep."""
    _set_rank(monkeypatch, rank=0)
    algorithm_class(_problem(), epsilons=[0.01, 0.01]).run(100)
    assert not [c for c in fake_borg if c[0] == "seed"]


def test_rank_zero_records_the_seeds(fake_borg, monkeypatch, tmp_path):
    _set_rank(monkeypatch, rank=0, size=4)
    ro.MMBorgMOEA(_problem(), epsilons=[0.01, 0.01], seed=66).run(100)
    record = json.loads((tmp_path / ro.BORG_SEEDS_FILE).read_text())
    assert record["base_seed"] == 66
    assert record["seeds"] == [66, 67, 68, 69]


def test_other_ranks_do_not_write_the_record(fake_borg, monkeypatch, tmp_path):
    _set_rank(monkeypatch, rank=2, size=4)
    ro.MMBorgMOEA(_problem(), epsilons=[0.01, 0.01], seed=66).run(100)
    assert not (tmp_path / ro.BORG_SEEDS_FILE).exists()


def test_moma_runs_pass_the_seed_only_when_opted_in():
    opted_in = MomaOptions(borg_seed_mode="seed_plus_rank")
    assert MomaOptions().borg_seed(66) is None
    assert opted_in.borg_seed(None) is None
    assert opted_in.borg_seed("66") == 66
    assert ro._borg_algorithm_kwargs(ro.MMBorgMOEA, opted_in, 66) == {"seed": 66}
    assert ro._borg_algorithm_kwargs(ro.MSBorgMOEA, opted_in, 66) == {"seed": 66}
    assert ro._borg_algorithm_kwargs(ro.EpsNSGAII, opted_in, 66) == {}
    assert ro._borg_algorithm_kwargs(ro.MMBorgMOEA, MomaOptions(), 66) == {}


def test_configuration_seed_accepts_zero(monkeypatch):
    """Configuration.seed(0) used to ignore 0 and seed from the clock."""
    seeds = []

    class FakeLibrary:
        def BORG_Random_seed(self, value):
            seeds.append(value.value)

        def __getattr__(self, name):
            return lambda *args, **kwargs: None

    monkeypatch.setattr(ctypes, "CDLL", lambda *args, **kwargs: FakeLibrary())
    monkeypatch.delitem(sys.modules, "solvers.moea.borg", raising=False)
    borg = importlib.import_module("solvers.moea.borg")
    try:
        borg.Configuration.seed(0)
        assert seeds[-1] == 0
        borg.Configuration.seed(12345)
        assert seeds[-1] == 12345
    finally:
        sys.modules.pop("solvers.moea.borg", None)
