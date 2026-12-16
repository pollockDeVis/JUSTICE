"""
B7: re-evaluation on all 1001 climate members (stage reevaluate).

The focal profiles are simulated with all members; with --payoff the payoff table
is computed on all members too (check X3). One test simulates a profile with all
1001 members: it needs about 6 GB, so run this file in its own process.
"""

import itertools
import json
import types

import numpy as np
import pandas as pd
import pytest

import moma_sites
from analysis.moma_pipeline import cli
from analysis.moma_pipeline import game as g
from analysis.moma_pipeline import postprocess as post
from analysis.moma_pipeline import reevaluate as re
from analysis.moma_pipeline import runfolder as rf
from justice.util import pareto_nash_search

UNIFORM = 2  # the focal profile of the test: every region plays candidate 2


@pytest.fixture(autouse=True)
def rank_zero(monkeypatch):
    for name in ["OMPI_COMM_WORLD_RANK", "PMI_RANK", "SLURM_PROCID", "MPI_RANK"]:
        monkeypatch.delenv(name, raising=False)


def _config():
    options = json.loads(moma_sites.MOMA_CONFIG.read_text())["moma_options"]
    config = moma_sites.small_config(options)
    config["epsilons"] = [0.01] * 6
    config["game"] = {"name": "gt", "seeds": [66], "islands": 5,
                      "nfe_per_island": 10, "pilot_nfe_per_island": 10}
    return config


def _run_with_equilibria(path):
    """Candidates, a Pareto-Nash table and focal profiles that all point to the
    uniform profile (2, 2, 2, 2, 2), so one simulation covers them."""
    run = rf.RunFolder(path)
    run.path.mkdir(parents=True)
    config = _config()
    run.write_config(config)
    candidates = post.candidates_stage(run)
    candidates.folder.mkdir()
    g.random_policies(config, 5, seed=4).to_csv(candidates.folder / post.CANDIDATES,
                                                index=False)
    candidates.done_path.touch()
    equilibria = post.equilibria_stage(run)
    equilibria.folder.mkdir()
    pn = pd.DataFrame([[UNIFORM] * 5, [0, 1, 2, 3, 4]], columns=post.ACTIONS)
    for k in range(5):
        pn[f"welfare_{k}"] = -100.0
    pn[post.FRACTION] = [0.5, 0.6]
    pn["is_undominated_equilibrium"] = [True, True]
    pn.to_csv(equilibria.folder / post.PARETO_NASH, index=False)
    profiles = [{"profile": p, "label": post.FOCAL_LABELS[p], "row": 0,
                 "actions": [UNIFORM] * 5, "welfare": [-100.0] * 5, "fraction": 0.5}
                for p in range(3)]
    rf.write_json(equilibria.folder / post.FOCAL, {"profiles": profiles})
    equilibria.done_path.touch()
    return run


# --------------------------------------------------------------------------------
# The members override of the payoff table
# --------------------------------------------------------------------------------
def test_init_worker_takes_the_members_from_the_config_unless_overridden():
    config = _config()
    bank = moma_sites.policy_bank(config)
    path = str(moma_sites.MAPPING_DIR)
    pareto_nash_search._init_worker(bank, config, 2, path)
    assert pareto_nash_search._G["no_of_ensembles"] == 2
    moma_sites.reset_models()
    pareto_nash_search._init_worker(bank, config, 2, path,
                                    climate_ensemble_members=[1, 2, 3])
    assert pareto_nash_search._G["no_of_ensembles"] == 3
    moma_sites.reset_models()


def test_the_payoff_table_passes_the_override_to_its_workers(tmp_path, monkeypatch):
    seen = {}

    class Pool:
        def __init__(self, processes, initializer, initargs):
            seen["initargs"] = initargs

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def imap_unordered(self, function, profiles, chunksize):
            for actions in profiles:
                yield actions, np.zeros(5), 0.5

    context = types.SimpleNamespace(Pool=Pool)
    monkeypatch.setattr(pareto_nash_search.mp, "get_context", lambda kind: context)
    run = _run_with_equilibria(tmp_path / "run")
    out = tmp_path / "payoff.csv"
    pareto_nash_search.run_5pow5_payoff_table(
        policy_csv_path=str(run.path / "03_reference" / post.CANDIDATES),
        config_path=str(run.config_path), out_csv_path=str(out), n_workers=2,
        climate_ensemble_members=None)
    assert seen["initargs"][-1] is None
    pareto_nash_search.run_5pow5_payoff_table(
        policy_csv_path=str(run.path / "03_reference" / post.CANDIDATES),
        config_path=str(run.config_path), out_csv_path=str(out), n_workers=2)
    assert seen["initargs"][-1] == pareto_nash_search.FROM_CONFIG
    assert len(pd.read_csv(out)) == 3125


# --------------------------------------------------------------------------------
# Focal profiles on all members
# --------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def reevaluated(tmp_path_factory):
    run = _run_with_equilibria(tmp_path_factory.mktemp("reeval") / "run")
    code = cli.main(["reevaluate", "--run", str(run.path), "--workers", "2"])
    g.reset_models()
    return run, code


def test_reevaluate_simulates_the_focal_profiles_with_all_members(reevaluated):
    from justice.util.pareto_nash_simulate import DEFAULT_DATASETS_TO_SAVE

    run, code = reevaluated
    assert code == 0
    folder = run.path / re.REEVAL_DIR
    config = json.loads((folder / re.ALL_MEMBERS_CONFIG).read_text())
    assert "climate_ensemble_members" not in config
    for key in DEFAULT_DATASETS_TO_SAVE:
        array = np.load(folder / re.SIMULATIONS / f"{key}_nash_profile_0.npy",
                        mmap_mode="r")
        if array.ndim == 3:
            assert array.shape[-1] == 1001, key
    summary = rf.read_json(folder / "focal_objectives.json")["profiles"]
    assert [p["profile"] for p in summary] == [0, 1, 2]
    assert summary[0]["fraction_50"] == 0.5
    assert 0.0 <= summary[0]["fraction_1001"] <= 1.0


def test_a_focal_profile_matches_run_momadps_policy(reevaluated):
    """A uniform profile is the candidate's joint policy, which run_momadps_policy
    already evaluates on all members. The welfare agrees only to about 1e-6:
    run_momadps_policy runs a freshly built model, the simulator one after
    model.reset(), and the two states differ (context/known_issues.md)."""
    from justice.util.output_data_processor import run_momadps_policy

    run, _ = reevaluated
    summary = rf.read_json(run.path / re.REEVAL_DIR / "focal_objectives.json")
    profile = summary["profiles"][0]
    g.reset_models()
    objectives, _ = run_momadps_policy(
        str(run.path / "03_reference" / post.CANDIDATES), UNIFORM, scenario=2,
        config_path=str(run.config_path), mapping_base_path="data/input")
    g.reset_models()
    assert profile["fraction_1001"] == objectives[-1]
    np.testing.assert_allclose(profile["welfare_1001"], objectives[:-1], rtol=1e-5)


def test_reevaluate_skips_when_done(reevaluated):
    run, _ = reevaluated
    done = run.path / re.REEVAL_DIR / "DONE"
    before = done.stat().st_mtime_ns
    assert cli.main(["reevaluate", "--run", str(run.path)]) == 0
    assert done.stat().st_mtime_ns == before


# --------------------------------------------------------------------------------
# The payoff table on all members (X3)
# --------------------------------------------------------------------------------
def test_compare_games_counts_the_equilibria_that_survive():
    pn_50 = pd.DataFrame([[0] * 5, [1] * 5, [2] * 5, [3] * 5], columns=post.ACTIONS)
    pn_50["is_undominated_equilibrium"] = [True, True, True, False]
    pn_all = pd.DataFrame([[1] * 5, [2] * 5, [4] * 5], columns=post.ACTIONS)
    pn_all["is_undominated_equilibrium"] = [True, False, True]
    result = re.compare_games(pn_50, pn_all)
    assert result["undominated_50"] == 3 and result["pareto_nash_all"] == 3
    assert result["still_equilibria"] == 2
    assert result["share_still_equilibria"] == pytest.approx(2 / 3)
    assert result["still_undominated"] == 1
    assert result["lost"] == [[0, 0, 0, 0, 0]]


def test_payoff_on_all_members_after_the_focal_stage(reevaluated, monkeypatch):
    run, _ = reevaluated
    calls = {}
    rng = np.random.default_rng(1)
    table = pd.DataFrame(list(itertools.product(range(5), repeat=5)),
                         columns=post.ACTIONS)
    for k in range(5):
        table[f"welfare_{k}"] = rng.normal(size=len(table))
    table[post.FRACTION] = rng.integers(15, 35, size=len(table)) * 0.02

    def fake_table(**kwargs):
        calls.update(kwargs)
        table.sample(frac=1.0, random_state=2).to_csv(kwargs["out_csv_path"],
                                                      index=False)

    monkeypatch.setattr(pareto_nash_search, "run_5pow5_payoff_table", fake_table)
    assert cli.main(["reevaluate", "--run", str(run.path), "--workers", "7",
                     "--payoff"]) == 0
    assert calls["climate_ensemble_members"] is None and calls["n_workers"] == 7
    assert calls["config_path"] == str(run.config_path)
    folder = run.path / re.REEVAL_DIR
    x3 = rf.read_json(folder / "x3.json")
    pn_all = pd.read_csv(folder / re.PARETO_NASH_ALL)
    assert x3["pareto_nash_all"] == len(pn_all)
    assert x3["undominated_50"] == 2
    assert (folder / "DONE.payoff").exists() and (folder / "DONE").exists()
    status = run.read_status()
    assert status["reevaluate"].startswith("DONE")
    assert status["reevaluate_payoff"].startswith("DONE")
