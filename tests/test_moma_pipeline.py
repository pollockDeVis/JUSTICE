"""
B2: the MOMA pipeline (analysis/moma_pipeline): game files, run folder, manifest,
STATUS and DONE markers, the stages prepilot, pilot, epsilons, seeds and joint, and
the settings of the parallel Borg (wall-clock limit, snapshot interval, evaluation
log, run folder).

MM-Borg and SLURM cannot run here, so the stages run serially with EpsNSGAII and a
tiny budget, and the Borg calls are checked with a fake solvers.moea.borg.
"""

import json
import os
import sys
import types

import numpy as np
import pandas as pd
import pytest
from platypus import Problem, Real

import moma_sites
import run_optimization as ro
from analysis.moma_pipeline import cli
from analysis.moma_pipeline import game as g
from analysis.moma_pipeline import optimization as opt
from analysis.moma_pipeline import runfolder as rf

GAMES = moma_sites.REPO_ROOT / "analysis" / "games"
G1 = {"R5ASIA": 0.0, "R5LAM": 0.0, "R5MAF": 0.0, "R5OECD": 0.015, "R5REF": 0.015}
G1M = {"R5ASIA": 0.015, "R5LAM": 0.015, "R5MAF": 0.015, "R5OECD": 0.0, "R5REF": 0.0}
RANK_VARIABLES = ["OMPI_COMM_WORLD_RANK", "PMI_RANK", "SLURM_PROCID", "MPI_RANK"]
SIZE_VARIABLES = ["OMPI_COMM_WORLD_SIZE", "PMI_SIZE", "SLURM_NTASKS", "MPI_SIZE"]
TINY = ["--optimizer", "EpsNSGAII", "--population-size", "10"]


@pytest.fixture(autouse=True)
def rank_zero(monkeypatch):
    """Tests run as a single process, rank 0, whatever the environment says."""
    for name in RANK_VARIABLES + SIZE_VARIABLES + ["BORG_ISLANDS", "BORG_RUNTIME_DIR"]:
        monkeypatch.delenv(name, raising=False)


def _set_rank(monkeypatch, rank, size=None):
    monkeypatch.setenv("PMI_RANK", str(rank))
    if size is not None:
        monkeypatch.setenv("PMI_SIZE", str(size))


# --------------------------------------------------------------------------------
# Game files
# --------------------------------------------------------------------------------
@pytest.mark.parametrize(
    "name, seeds, rates",
    [("g0", [66, 555], None), ("g1", [66], G1), ("g1m", [66], G1M)],
)
def test_game_files_are_the_moma_config_plus_the_game(name, seeds, rates):
    base = json.loads(moma_sites.MOMA_CONFIG.read_text())
    config = g.load_game(GAMES / f"{name}.json")
    game = config.pop("game")
    assert game == {"name": name, "seeds": seeds, "islands": 5,
                    "nfe_per_island": 200000, "pilot_nfe_per_island": 20000}
    assert config["moma_options"].pop("regional_time_preference", None) == rates
    if name != "g0":
        # g1 and g1m are frozen until g1s and g1d replace them: they predate fix 9
        base["moma_options"].pop("model_reset")
    assert config == base  # every other key unchanged


def test_check_game_refuses_bad_blocks():
    config = g.load_game(GAMES / "g0.json")
    for bad in [{}, {"game": {**config["game"], "seeds": []}},
                {"game": {**config["game"], "seeds": [66, 66]}},
                {"game": {**config["game"], "islands": "5"}}]:
        with pytest.raises(rf.StageFailed):
            g.check_game({**config, **bad} if bad else
                         {k: v for k, v in config.items() if k != "game"})
    unknown = {**config, "moma_options": {**config["moma_options"],
                                          "regional_time_preference": {**G1, "R5X": 0}}}
    with pytest.raises(rf.StageFailed, match="unknown names"):
        g.check_game(unknown)


def test_seeds_command_prints_the_seeds(capsys):
    assert cli.main(["seeds", "--game", str(GAMES / "g0.json")]) == 0
    assert capsys.readouterr().out.strip() == "66 555"


# --------------------------------------------------------------------------------
# The problem the pipeline evaluates is the optimizer's problem
# --------------------------------------------------------------------------------
class _FakeEvaluator:
    """Stands in for the EMA evaluator: records the model, optimizes nothing."""

    models: list = []
    calls: list = []

    def __init__(self, model):
        _FakeEvaluator.models.append(model)

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def optimize(self, **kwargs):
        _FakeEvaluator.calls.append(kwargs)
        return pd.DataFrame()


@pytest.fixture
def fake_evaluator(monkeypatch):
    _FakeEvaluator.models, _FakeEvaluator.calls = [], []
    monkeypatch.setattr(ro, "SequentialEvaluator", _FakeEvaluator)
    return _FakeEvaluator


def test_pipeline_problem_is_the_optimizers(fake_evaluator, tmp_path):
    config_path = GAMES / "g1.json"
    ro.run_optimization_momadps(str(config_path), nfe=10, seed=66,
                                run_dir=str(tmp_path / "run"))
    (model,) = fake_evaluator.models
    config = g.load_game(config_path)
    constants = {c.name: c.value for c in model.constants}
    assert constants == g.wrapper_constants(config)
    names, lows, highs = g.levers(config)
    assert [lever.name for lever in model.levers] == names
    assert [lever.lower_bound for lever in model.levers] == lows.tolist()
    assert [lever.upper_bound for lever in model.levers] == highs.tolist()
    assert [o.name for o in model.outcomes] == g.OBJECTIVES


def test_g0_and_the_moma_config_give_identical_objectives():
    """Bit for bit, three random policies, the 50 climate members of the config."""
    g0 = g.load_game(GAMES / "g0.json")
    base = json.loads(moma_sites.MOMA_CONFIG.read_text())
    policies = g.random_policies(base, 3, seed=1)
    through_g0 = g.evaluate(g0, policies).to_numpy()
    through_base = g.evaluate(base, policies).to_numpy()
    g.reset_models()
    np.testing.assert_array_equal(through_g0, through_base)


def test_evaluate_matches_the_wrapper_called_directly():
    from justice.util.EMA_model_wrapper import model_wrapper_momadps

    config = moma_sites.small_config(json.loads(moma_sites.MOMA_CONFIG.read_text())
                                     ["moma_options"])
    policies = g.random_policies(config, 2, seed=3)
    got = g.evaluate(config, policies).to_numpy()
    g.reset_models()
    constants = g.wrapper_constants(config)
    direct = [model_wrapper_momadps(**constants, **row.to_dict(), ssp_rcp_scenario=2)
              for _, row in policies.iterrows()]
    g.reset_models()
    np.testing.assert_array_equal(got, np.array(direct))


def test_random_policies_are_uniform_in_the_lever_bounds():
    config = g.load_game(GAMES / "g0.json")
    policies = g.random_policies(config, 100, seed=0)
    _, lows, highs = g.levers(config)
    assert policies.shape == (100, 175)
    assert np.all(policies.to_numpy() >= lows) and np.all(policies.to_numpy() <= highs)
    pd.testing.assert_frame_equal(policies, g.random_policies(config, 100, seed=0))


# --------------------------------------------------------------------------------
# Run folder: STATUS, manifest, DONE
# --------------------------------------------------------------------------------
def test_a_stage_skips_when_done_and_starts_from_scratch_otherwise(tmp_path):
    run = rf.RunFolder(tmp_path / "run")
    stage = run.stage("joint_seed_66", "02_joint/seed_66")
    calls = []

    def body():
        calls.append(1)
        (stage.folder / "archive.csv").write_text("x")

    assert rf.run_stage(run, stage, body) == 0
    assert stage.is_done() and calls == [1]
    assert rf.run_stage(run, stage, body) == 0  # skipped
    assert calls == [1]

    stage.done_path.unlink()
    (stage.folder / "left_over.txt").write_text("from a killed job")
    assert rf.run_stage(run, stage, body) == 0
    assert calls == [1, 1]
    assert sorted(p.name for p in stage.folder.iterdir()) == ["DONE", "archive.csv"]


def test_a_stage_sharing_a_folder_removes_only_its_outputs(tmp_path):
    run = rf.RunFolder(tmp_path / "run")
    owner = run.stage("pilot", "01_pilot")
    second = run.stage("epsilons", "01_pilot", marker="DONE.epsilons",
                       outputs=["epsilons.json"])
    rf.run_stage(run, owner, lambda: (owner.folder / "archive.csv").write_text("a"))
    (owner.folder / "epsilons.json").write_text("old")
    rf.run_stage(run, second, lambda: (second.folder / "epsilons.json").write_text("new"))
    assert (owner.folder / "archive.csv").read_text() == "a"
    assert (owner.folder / "epsilons.json").read_text() == "new"
    assert owner.is_done() and second.is_done()


def test_status_and_manifest_record_each_stage(tmp_path):
    run = rf.RunFolder(tmp_path / "run")

    def fail():
        raise rf.StageFailed("no archive")

    def decide():
        raise rf.NeedsDecision("no filter leaves five candidates")

    assert rf.run_stage(run, run.stage("a", "a"), lambda: None,
                        arguments={"nfe": 5}, seeds=[66]) == 0
    assert rf.run_stage(run, run.stage("b", "b"), fail) == rf.EXIT_FAILED
    assert rf.run_stage(run, run.stage("c", "c"), decide) == rf.EXIT_NEEDS_DECISION
    status = {k: v.split()[0] for k, v in run.read_status().items()}
    assert status == {"a": "DONE", "b": "FAILED", "c": "NEEDS_DECISION"}
    stages = run.read_manifest()["stages"]
    assert stages["a"]["arguments"] == {"nfe": 5} and stages["a"]["seeds"] == [66]
    assert stages["a"]["start"] <= stages["a"]["end"]
    assert stages["b"]["reason"] == "StageFailed: no archive"
    assert stages["c"]["status"] == "NEEDS_DECISION"
    assert not (tmp_path / "run" / "b" / "DONE").exists()
    # one line per stage, rewritten in place
    rf.run_stage(run, run.stage("b", "b"), lambda: None)
    lines = run.status_path.read_text().splitlines()
    assert [line.split()[:2] for line in lines] == [
        ["a", "DONE"], ["b", "DONE"], ["c", "NEEDS_DECISION"]]


def test_a_crash_is_recorded_as_failed(tmp_path):
    run = rf.RunFolder(tmp_path / "run")

    def crash():
        raise KeyError("epsilons")

    assert rf.run_stage(run, run.stage("a", "a"), crash) == rf.EXIT_FAILED
    assert run.read_status()["a"].startswith("FAILED")


def test_other_ranks_write_nothing(tmp_path, monkeypatch):
    run = rf.RunFolder(tmp_path / "run")
    _set_rank(monkeypatch, rank=3, size=61)
    calls = []
    serial = run.stage("epsilons", "01_pilot", marker="DONE.e", outputs=[])
    parallel = run.stage("pilot", "01_pilot", mpi=True)
    assert rf.run_stage(run, serial, lambda: calls.append("serial")) == 0
    assert rf.run_stage(run, parallel, lambda: calls.append("mpi")) == 0
    assert calls == ["mpi"]  # every rank runs an optimization, rank 0 does the rest
    assert not (tmp_path / "run").exists()


def test_the_commit_comes_from_git_or_the_commit_file(tmp_path):
    from_git = rf.commit_of()
    assert from_git["source"] == "git" and len(from_git["commit"]) == 40
    (tmp_path / "COMMIT").write_text("abc123\n")
    assert rf.commit_of(tmp_path) == {"commit": "abc123", "source": "COMMIT"}
    assert rf.commit_of(tmp_path / "nowhere")["commit"] is None


# --------------------------------------------------------------------------------
# Dry run: prepilot, pilot, epsilons, joint, serially with EpsNSGAII
# --------------------------------------------------------------------------------
def _tiny_game(path, seeds=(66, 555)):
    config = g.load_game(GAMES / "g1.json")
    config["climate_ensemble_members"] = config["climate_ensemble_members"][:2]
    config["game"]["seeds"] = list(seeds)
    path.write_text(json.dumps(config))
    return path


@pytest.fixture(scope="module")
def dry_run(tmp_path_factory):
    root = tmp_path_factory.mktemp("dry_run")
    game_file, run = _tiny_game(root / "tiny.json"), root / "run"
    codes = [
        cli.main(["prepilot", "--game", str(game_file), "--run", str(run),
                  "--n-policies", "12"]),
        cli.main(["pilot", "--run", str(run), "--nfe", "20", *TINY]),
        cli.main(["epsilons", "--run", str(run)]),
    ]
    for seed in (66, 555):
        codes.append(cli.main(["joint", "--run", str(run), "--seed", str(seed),
                               "--nfe", "20", *TINY]))
    g.reset_models()
    return {"game": game_file, "run": run, "codes": codes}


def test_dry_run_writes_the_run_folder(dry_run):
    run = dry_run["run"]
    assert dry_run["codes"] == [0] * 5
    expected = [
        "config.json", "manifest.json", "STATUS",
        "00_prepilot/DONE", "00_prepilot/ranges.json", "00_prepilot/pilot_epsilons.json",
        "00_prepilot/policies.csv", "00_prepilot/config_pilot.json",
        "01_pilot/DONE", "01_pilot/final_archive.csv",
        "01_pilot/DONE.epsilons", "01_pilot/epsilons.json", "01_pilot/pilot_report.json",
        "02_joint/seed_66/DONE", "02_joint/seed_66/final_archive.csv",
        "02_joint/seed_555/DONE", "02_joint/seed_555/final_archive.csv",
    ]
    for name in expected:
        assert (run / name).exists(), name
    status = rf.RunFolder(run).read_status()
    assert list(status) == ["prepilot", "pilot", "epsilons", "joint_seed_66",
                            "joint_seed_555"]
    assert all(v.startswith("DONE") for v in status.values())
    manifest = json.loads((run / "manifest.json").read_text())
    assert manifest["game"] == "g1"
    assert manifest["game_sha256"] == rf.sha256(dry_run["game"])
    assert manifest["commit"]["source"] == "git"
    assert manifest["environment"]["packages"]
    assert manifest["stages"]["joint_seed_555"]["seeds"] == [555]
    assert manifest["stages"]["pilot"]["seeds"] == [66]  # the first seed of the game


def test_dry_run_epsilons(dry_run):
    run = dry_run["run"]
    pilot = json.loads((run / "00_prepilot/pilot_epsilons.json").read_text())
    ranges = json.loads((run / "00_prepilot/ranges.json").read_text())["objectives"]
    expected = [0.02 * ranges[w]["range"] for w in g.WELFARE] + [0.01]
    np.testing.assert_allclose(pilot["epsilons"], expected, rtol=1e-15)
    final = json.loads((run / "01_pilot/epsilons.json").read_text())
    report = json.loads((run / "01_pilot/pilot_report.json").read_text())
    assert report["direction_checks"] == ["ok"]
    assert final["welfare_share"] == 0.01
    expected = [0.01 * report["ranges"][w] for w in g.WELFARE] + [0.01]
    np.testing.assert_allclose(final["epsilons"], expected, rtol=1e-15)
    config = json.loads((run / "config.json").read_text())
    assert config["epsilons"] == final["epsilons"]
    joint = json.loads((run / "manifest.json").read_text())["stages"]["joint_seed_66"]
    assert joint["arguments"]["epsilons"] == final["epsilons"]


def test_dry_run_second_call_skips(dry_run):
    run = dry_run["run"]
    before = {p: p.stat().st_mtime_ns for p in run.rglob("*") if p.is_file()
              and p.name not in ("STATUS", "manifest.json")}
    manifest = json.loads((run / "manifest.json").read_text())
    assert cli.main(["prepilot", "--game", str(dry_run["game"]), "--run", str(run)]) == 0
    assert cli.main(["pilot", "--run", str(run), *TINY]) == 0
    assert cli.main(["epsilons", "--run", str(run)]) == 0
    assert cli.main(["joint", "--run", str(run), "--seed", "66", *TINY]) == 0
    after = {p: p.stat().st_mtime_ns for p in before}
    assert after == before
    assert json.loads((run / "manifest.json").read_text()) == manifest


def test_prepilot_refuses_a_changed_game_file(dry_run, tmp_path):
    changed = _tiny_game(tmp_path / "tiny.json", seeds=(66,))
    assert cli.main(["prepilot", "--game", str(changed), "--run",
                     str(dry_run["run"])]) == 1


def test_joint_refuses_a_seed_that_is_not_the_games(dry_run):
    assert cli.main(["joint", "--run", str(dry_run["run"]), "--seed", "7", *TINY]) == 1
    assert "joint_seed_7" not in rf.RunFolder(dry_run["run"]).read_status()


def test_joint_needs_the_epsilons(tmp_path):
    game_file, run = _tiny_game(tmp_path / "tiny.json"), tmp_path / "run"
    assert cli.main(["prepilot", "--game", str(game_file), "--run", str(run),
                     "--n-policies", "3"]) == 0
    g.reset_models()
    assert cli.main(["joint", "--run", str(run), "--seed", "66", *TINY]) == 1
    assert rf.RunFolder(run).read_status()["joint_seed_66"].startswith("FAILED")


# --------------------------------------------------------------------------------
# Epsilons from synthetic pilot islands
# --------------------------------------------------------------------------------
def _pilot_run(tmp_path, islands):
    """A run folder whose pilot left the given island archives (objective arrays)."""
    run = rf.RunFolder(tmp_path / "run")
    run.path.mkdir()
    run.write_config({"epsilons": [10] * 5 + [0.01], "game": {"seeds": [66]}})
    prepilot, pilot = opt.prepilot_stage(run), opt.pilot_stage(run)
    prepilot.folder.mkdir()
    rf.write_json(prepilot.folder / "pilot_epsilons.json",
                  {"epsilons": [1e-6] * 5 + [0.01]})
    prepilot.done_path.touch()
    for i, values in enumerate(islands):
        folder = pilot.folder / g.INTERMEDIATE / f"mm_{i}"
        folder.mkdir(parents=True)
        pd.DataFrame(values * 0 - 1, columns=g.OBJECTIVES).to_csv(folder / "100.csv")
        pd.DataFrame(values, columns=g.OBJECTIVES).to_csv(folder / "2000.csv",
                                                          index=False)
    pilot.done_path.touch()
    return run


def _plane(n, seed):
    """n mutually nondominated points: welfare on the plane sum = 1, fraction 0.5."""
    rng = np.random.default_rng(seed)
    welfare = rng.dirichlet(np.ones(5), size=n)
    return np.hstack([welfare, np.full((n, 1), 0.5)])


def test_epsilons_from_the_last_snapshot_of_each_island(tmp_path):
    run = _pilot_run(tmp_path, [_plane(30, 0), _plane(30, 1)])
    assert cli.main(["epsilons", "--run", str(run.path)]) == 0
    report = rf.read_json(run.path / "01_pilot/pilot_report.json")
    assert report["n_islands"] == 2 and report["source"] == "island snapshots"
    assert report["direction_checks"] == ["ok", "ok"]
    front = np.vstack([_plane(30, 0), _plane(30, 1)])
    ranges = front[:, :5].max(axis=0) - front[:, :5].min(axis=0)
    np.testing.assert_allclose(run.read_config()["epsilons"],
                               list(0.01 * ranges) + [0.01], rtol=1e-12)


def test_epsilons_widen_when_the_front_is_too_large(tmp_path, monkeypatch):
    monkeypatch.setattr(opt, "MAX_FRONT_SIZE", 3)
    run = _pilot_run(tmp_path, [_plane(200, 0)])
    assert cli.main(["epsilons", "--run", str(run.path)]) == 0
    chosen = rf.read_json(run.path / "01_pilot/epsilons.json")
    assert [s["welfare_share"] for s in chosen["steps"]] == [0.01, 0.02, 0.05]
    assert chosen["welfare_share"] == 0.05
    sizes = [s["front_size"] for s in chosen["steps"]]
    assert sizes == sorted(sizes, reverse=True) and sizes[0] > 3


def test_epsilons_fail_when_an_island_was_not_optimized_as_declared(tmp_path):
    minimized = _plane(20, 0)
    minimized[:, :5] += np.linspace(0, 1, 20)[:, None]  # rows dominate each other
    run = _pilot_run(tmp_path, [_plane(20, 1), minimized])
    assert cli.main(["epsilons", "--run", str(run.path)]) == rf.EXIT_FAILED
    assert run.read_status()["epsilons"].startswith("FAILED")
    assert rf.read_json(run.path / "01_pilot/pilot_report.json")["direction_checks"][1] \
        != "ok"
    assert run.read_config()["epsilons"] == [10] * 5 + [0.01]  # unchanged


# --------------------------------------------------------------------------------
# Parallel Borg: run folder, wall-clock limit, snapshot interval, evaluation log
# --------------------------------------------------------------------------------
@pytest.fixture
def fake_borg(monkeypatch, tmp_path):
    """A fake solvers.moea.borg that records solveMPI's arguments."""
    record = {"solve": [], "frequency": [], "callbacks": []}

    class Library:
        def BORG_Algorithm_output_frequency(self, value):
            record["frequency"].append(value.value)

    class Borg:
        def __init__(self, nvars, nobjs, nconstr, callback):
            record["callbacks"].append(callback)

        def setBounds(self, *bounds):
            pass

        def setEpsilons(self, *epsilons):
            pass

        def solveMPI(self, **kwargs):
            record["solve"].append(kwargs)
            return None

    class Configuration:
        libborg = Library()

        @staticmethod
        def setBorgLibrary(path=None):
            pass

        @staticmethod
        def startMPI():
            pass

        @staticmethod
        def stopMPI():
            pass

        @staticmethod
        def seed(value=None):
            pass

    module = types.ModuleType("solvers.moea.borg")
    module.Borg, module.Configuration = Borg, Configuration
    monkeypatch.setitem(sys.modules, "solvers.moea.borg", module)
    monkeypatch.setenv("BORG_RUNTIME_DIR", str(tmp_path))
    record["Configuration"] = Configuration
    return record


def _problem():
    problem = Problem(2, 2)
    problem.types[:] = Real(0.0, 1.0)
    problem.directions[:] = Problem.MINIMIZE
    problem.function = lambda x: [x[0], x[1]]
    return problem


@pytest.mark.parametrize("algorithm_class", [ro.MMBorgMOEA, ro.MSBorgMOEA])
def test_without_settings_the_borg_call_is_the_v110_one(algorithm_class, fake_borg):
    algorithm_class(_problem(), epsilons=[0.01, 0.01]).run(100)
    (solve,) = fake_borg["solve"]
    assert set(solve) == {"islands", "maxEvaluations", "runtime"}
    assert fake_borg["frequency"] == []


@pytest.mark.parametrize("algorithm_class", [ro.MMBorgMOEA, ro.MSBorgMOEA])
def test_the_wall_clock_limit_and_snapshot_interval_reach_borg(algorithm_class, fake_borg):
    algorithm_class(_problem(), epsilons=[0.01, 0.01], max_time_hours=7.5,
                    output_frequency=1000).run(200000)
    (solve,) = fake_borg["solve"]
    assert solve["maxTime"] == 7.5 and solve["maxEvaluations"] == 200000
    assert fake_borg["frequency"] == [1000]


def test_a_library_without_the_snapshot_symbol_keeps_the_default(fake_borg, capsys):
    del type(fake_borg["Configuration"].libborg).BORG_Algorithm_output_frequency
    ro.MMBorgMOEA(_problem(), epsilons=[0.01, 0.01], output_frequency=1000).run(10)
    assert fake_borg["solve"] and fake_borg["frequency"] == []
    assert "not exported" in capsys.readouterr().out


def test_the_settings_go_only_to_the_parallel_borg():
    from justice.util.moma_options import MomaOptions

    options = MomaOptions(borg_seed_mode="seed_plus_rank")
    settings = {"max_time_hours": 2.0, "output_frequency": 1000, "log_evaluations": True}
    assert ro._borg_algorithm_kwargs(ro.EpsNSGAII, options, 66, **settings) == {}
    assert ro._borg_algorithm_kwargs(ro.MMBorgMOEA, options, 66, **settings) == {
        "seed": 66, **settings}
    assert ro._borg_algorithm_kwargs(ro.MMBorgMOEA, MomaOptions(), 66) == {}


def test_islands_of_the_ranks_as_borgmm_assigns_them():
    # 61 ranks, 5 islands: rank 0 is the controller, then 12 ranks per island
    islands = [ro._mm_island(r, 61, 5) for r in range(61)]
    assert islands[0] == -1
    assert islands[1:13] == [0] * 12 and islands[49:61] == [4] * 12
    # 63 ranks: the two left over go to islands by rank modulo islands
    assert ro._mm_island(61, 63, 5) == 1 and ro._mm_island(62, 63, 5) == 2
    assert ro._mm_island(7, 13, 1) == 0


def test_the_evaluation_log_writes_one_file_per_rank(fake_borg, monkeypatch, tmp_path):
    _set_rank(monkeypatch, rank=14, size=61)
    monkeypatch.setenv("BORG_ISLANDS", "5")
    algorithm = ro.MMBorgMOEA(_problem(), epsilons=[0.01, 0.01], log_evaluations=True)
    algorithm.run(10)
    (callback,) = fake_borg["callbacks"]
    calls = []
    monkeypatch.setattr(algorithm, "_evaluate_directly", lambda x: calls.append(x)
                        or [0.0, 0.0])
    callback(0.25, 0.5)
    callback(0.75, 1.0)
    (log,) = (tmp_path / "evaluations").iterdir()
    assert log.name == "island_1_rank_14.txt"
    lines = [line.split() for line in log.read_text().splitlines()]
    assert [[float(v) for v in line[1:]] for line in lines] == [[0.25, 0.5], [0.75, 1.0]]
    assert float(lines[0][0]) <= float(lines[1][0])  # start times
    assert len(calls) == 2


def test_run_dir_replaces_the_generated_folder(fake_evaluator, tmp_path):
    ro.run_optimization_momadps(str(GAMES / "g0.json"), nfe=10, seed=66,
                                datapath=str(tmp_path / "data"),
                                run_dir=str(tmp_path / "02_joint" / "seed_66"))
    assert os.environ["BORG_RUNTIME_DIR"] == str(tmp_path / "02_joint" / "seed_66")
    assert (tmp_path / "02_joint" / "seed_66").is_dir()
    assert not (tmp_path / "data").exists()
    ro.run_optimization_momadps(str(GAMES / "g0.json"), nfe=10, seed=66,
                                datapath=str(tmp_path / "data"))
    (generated,) = (tmp_path / "data").iterdir()
    assert generated.name.startswith("MOMADPS_") and generated.name.endswith("_ref2_66")


def test_the_runners_pass_the_settings_to_the_optimizer(fake_evaluator, tmp_path):
    ro.run_optimization_momadps(str(GAMES / "g0.json"), nfe=10, seed=66,
                                run_dir=str(tmp_path / "a"),
                                optimizer=ro.Optimizer.MMBorgMOEA, max_time_hours=1.5,
                                output_frequency=500)
    (call,) = fake_evaluator.calls
    assert call["algorithm"] is ro.MMBorgMOEA
    assert call["max_time_hours"] == 1.5 and call["output_frequency"] == 500
    assert call["seed"] == 66  # g0 opts in to seed_plus_rank
