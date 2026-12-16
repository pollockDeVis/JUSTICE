"""
B6: the deviation test of the focal profiles. Stage single runs one region's
policy free while the other four play their strategy of a focal profile; stage
verdict says per profile and region whether the region gains by deviating (FAIL),
stays within one epsilon of its payoff (PASS), or neither (INCONCLUSIVE).
"""

import json
import os
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

import moma_sites
import run_optimization as ro
from analysis.moma_pipeline import cli
from analysis.moma_pipeline import game as g
from analysis.moma_pipeline import postprocess as post
from analysis.moma_pipeline import runfolder as rf
from analysis.moma_pipeline import single as sa

NAMES = ["R5ASIA", "R5LAM", "R5MAF", "R5OECD", "R5REF"]
EPSILONS = [0.01, 0.02, 0.03, 0.04, 0.05, 0.01]
TINY = ["--optimizer", "EpsNSGAII", "--population-size", "10"]


@pytest.fixture(autouse=True)
def rank_zero(monkeypatch):
    for name in ["OMPI_COMM_WORLD_RANK", "PMI_RANK", "SLURM_PROCID", "MPI_RANK",
                 "BORG_ISLANDS", "BORG_RUNTIME_DIR"]:
        monkeypatch.delenv(name, raising=False)


# --------------------------------------------------------------------------------
# The verdict rule
# --------------------------------------------------------------------------------
W, F, EW, EF = -100.0, 0.50, 0.01, 0.01


def _verdict(points):
    points = np.array(points, dtype=float)
    return sa.verdict_of(points[:, 0], points[:, 1], W, F, EW, EF)


def test_a_front_that_beats_the_payoff_by_more_than_an_epsilon_fails():
    assert _verdict([[W + 0.005, F], [W + 0.02, F - 0.02], [W - 1, 0.1]]) == sa.FAIL
    assert _verdict([[W, F - 0.04]]) == sa.FAIL  # same welfare, far lower fraction
    assert _verdict([[W + 0.05, F]]) == sa.FAIL  # higher welfare, same fraction


def test_a_front_that_reaches_the_payoff_passes():
    # one point within an epsilon of (w*, f*), the others worse in one objective
    assert _verdict([[W + 0.005, F + 0.004], [W + 0.5, F + 0.1], [W - 0.5, F - 0.1]]) \
        == sa.PASS
    # better, but by less than one epsilon in both: not a gain
    assert _verdict([[W + 0.009, F - 0.009]]) == sa.PASS


def test_a_front_that_neither_beats_nor_reaches_the_payoff_is_inconclusive():
    assert _verdict([[W - 0.5, F], [W + 0.5, F + 0.2], [W - 0.02, F - 0.005]]) \
        == sa.INCONCLUSIVE


def test_a_gain_must_not_cost_in_the_other_objective():
    # more welfare but a higher fraction is a trade-off, not a gain
    assert _verdict([[W + 1.0, F + 0.02]]) == sa.INCONCLUSIVE


def test_single_agent_epsilons_are_a_fifth_of_the_joint_welfare_epsilon():
    assert sa.single_epsilons({"epsilons": EPSILONS}, 3) == [0.04 / 5, 0.01]


# --------------------------------------------------------------------------------
# A run folder up to the equilibria
# --------------------------------------------------------------------------------
FOCAL_ROWS = [2, 0, 1]
PROFILES = [[1, 1, 1, 1, 1], [0, 1, 2, 3, 4], [4, 3, 2, 1, 0]]


def _small_config():
    options = json.loads(moma_sites.MOMA_CONFIG.read_text())["moma_options"]
    config = moma_sites.small_config(options)
    config["epsilons"] = EPSILONS
    config["game"] = {"name": "gt", "seeds": [66, 555], "islands": 5,
                      "nfe_per_island": 10, "pilot_nfe_per_island": 10}
    return config


def _run_with_equilibria(path):
    run = rf.RunFolder(path)
    run.path.mkdir(parents=True)
    config = _small_config()
    run.write_config(config)
    candidates = post.candidates_stage(run)
    candidates.folder.mkdir()
    g.random_policies(config, 5, seed=4).to_csv(candidates.folder / post.CANDIDATES,
                                                index=False)
    candidates.done_path.touch()
    candidates.folder.joinpath("DONE").touch()
    equilibria = post.equilibria_stage(run)
    equilibria.folder.mkdir()
    rows = {2: PROFILES[0], 0: PROFILES[1], 1: PROFILES[2]}
    pn = pd.DataFrame([rows[i] for i in range(3)], columns=post.ACTIONS)
    for k in range(5):
        pn[f"welfare_{k}"] = -100.0 - k
    pn[post.FRACTION] = [0.6, 0.5, 0.4]  # rows 0, 1, 2 = profiles 1, 2, 0
    pn.to_csv(equilibria.folder / post.PARETO_NASH, index=False)
    profiles = [{"profile": p, "label": post.FOCAL_LABELS[p], "row": row,
                 "actions": rows[row],
                 "welfare": [-100.0 - k for k in range(5)],
                 "fraction": float(pn.loc[row, post.FRACTION])}
                for p, row in enumerate(FOCAL_ROWS)]
    rf.write_json(equilibria.folder / post.FOCAL,
                  {"profiles": profiles, "uniform_in_pn_star": 1})
    equilibria.done_path.touch()
    equilibria.folder.joinpath("DONE").touch()
    return run


class _FakeEvaluator:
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


def test_single_fixes_the_others_at_the_focal_profile(tmp_path, monkeypatch):
    _FakeEvaluator.models, _FakeEvaluator.calls = [], []
    monkeypatch.setattr(ro, "SequentialEvaluator", _FakeEvaluator)
    run = _run_with_equilibria(tmp_path / "run")
    assert cli.main(["single", "--run", str(run.path), "--profile", "2", "--agent", "1",
                     "--nfe", "10", "--max-time-hours", "2.5"]) == 0
    (model,), (call,) = _FakeEvaluator.models, _FakeEvaluator.calls
    constants = {c.name: c.value for c in model.constants}
    assert constants["variable_macro_index"] == 1
    candidates = g.read_archive(run.path / post.REFERENCE_DIR / post.CANDIDATES)
    actions = PROFILES[2]  # focal profile 2 is row 1 of pareto_nash.csv
    for m in range(5):
        row = candidates.iloc[actions[m]]
        assert constants["fixed_centers"][m] == pytest.approx(
            [row[f"center {m} {i}"] for i in range(15)], rel=1e-15)
        assert constants["fixed_weights"][m] == pytest.approx(
            [row[f"weights {m} {i}"] for i in range(5)], rel=1e-15)
    assert [lever.name for lever in model.levers][0] == "center 1 0"
    assert [o.name for o in model.outcomes] == ["macro_welfare_R5LAM", g.FRACTION]
    assert call["epsilons"] == [0.02 / 5, 0.01]
    assert call["algorithm"] is ro.MMBorgMOEA
    assert call["max_time_hours"] == 2.5 and call["output_frequency"] == 1000
    assert call["seed"] == 66  # the first seed of the game
    folder = run.path / "06_single/profile_2/agent_1"
    assert os.environ["BORG_RUNTIME_DIR"] == str(folder)
    assert (folder / "DONE").exists()
    record = run.read_manifest()["stages"]["single_p2_a1"]
    assert record["seeds"] == [66] and record["arguments"]["epsilons"] == [0.004, 0.01]


def test_single_needs_the_equilibria_and_its_arguments(tmp_path):
    run = _run_with_equilibria(tmp_path / "run")
    assert cli.main(["single", "--run", str(run.path), "--profile", "0", "--agent",
                     "0", *TINY]) == rf.EXIT_FAILED  # no --nfe
    with pytest.raises(SystemExit):
        cli.main(["single", "--run", str(run.path), "--profile", "3", "--agent", "0",
                  "--nfe", "5"])
    (run.path / post.GAME_DIR / "DONE.equilibria").unlink()
    assert cli.main(["single", "--run", str(run.path), "--profile", "0", "--agent",
                     "0", "--nfe", "5", *TINY]) == rf.EXIT_FAILED


def test_single_runs_serially_and_skips_when_done(tmp_path):
    run = _run_with_equilibria(tmp_path / "run")
    arguments = ["single", "--run", str(run.path), "--profile", "1", "--agent", "4",
                 "--nfe", "20", *TINY]
    assert cli.main(arguments) == 0
    g.reset_models()
    folder = run.path / "06_single/profile_1/agent_4"
    archive = g.read_archive(folder / g.FINAL_ARCHIVE)
    assert {"center 4 0", "macro_welfare_R5REF", g.FRACTION} <= set(archive.columns)
    assert len(archive) >= 1
    before = (folder / "DONE").stat().st_mtime_ns
    assert cli.main(arguments) == 0
    assert (folder / "DONE").stat().st_mtime_ns == before


# --------------------------------------------------------------------------------
# The verdict stage
# --------------------------------------------------------------------------------
def _single_runs(run, fronts):
    """Write the final archive of each single-agent run: fronts[(p, k)] = points."""
    for (p, k), points in fronts.items():
        stage = sa.single_stage(run, p, k)
        stage.folder.mkdir(parents=True, exist_ok=True)
        frame = pd.DataFrame(points, columns=[f"macro_welfare_{NAMES[k]}", g.FRACTION])
        frame.insert(0, f"center {k} 0", 0.5)
        frame.to_csv(stage.folder / g.FINAL_ARCHIVE, index=False)
        stage.done_path.touch()


def _fronts():
    """Payoff of region k at each focal profile: welfare -100 - k, fraction 0.4,
    0.6, 0.5 for profiles 0, 1, 2 (rows 2, 0, 1)."""
    fraction = {0: 0.4, 1: 0.6, 2: 0.5}
    fronts = {}
    for p in range(3):
        for k in range(5):
            w, f = -100.0 - k, fraction[p]
            fronts[(p, k)] = [[w - 0.5, f + 0.1]]  # INCONCLUSIVE by default
    fronts[(0, 0)] = [[-100.0 + 0.5, 0.4], [-101.0, 0.3]]  # FAIL: +0.5 welfare
    fronts[(1, 3)] = [[-103.0 + 0.001, 0.6 + 0.005], [-110.0, 0.2]]  # PASS
    fronts[(2, 4)] = [[-104.0, 0.5 - 0.02]]  # FAIL: fraction lower by 2 epsilons
    return fronts


def test_verdict_per_profile_and_region(tmp_path):
    run = _run_with_equilibria(tmp_path / "run")
    _single_runs(run, _fronts())
    assert cli.main(["verdict", "--run", str(run.path)]) == 0
    result = rf.read_json(run.path / "06_single/verdicts.json")
    verdicts = {(v["profile"], v["agent"]): v for v in result["verdicts"]}
    assert len(verdicts) == 15
    assert verdicts[(0, 0)]["verdict"] == sa.FAIL
    assert verdicts[(1, 3)]["verdict"] == sa.PASS
    assert verdicts[(2, 4)]["verdict"] == sa.FAIL
    assert result["counts"] == {"PASS": 1, "FAIL": 2, "INCONCLUSIVE": 12}
    assert result["by_profile"]["0"] == {"PASS": 0, "FAIL": 1, "INCONCLUSIVE": 4}
    first = verdicts[(0, 0)]
    assert (first["w_star"], first["f_star"], first["e_w"], first["e_f"]) == (
        -100.0, 0.4, 0.01, 0.01)
    assert first["region"] == "R5ASIA" and first["row"] == 2
    best = first["highest_welfare_point"]
    assert best["welfare_gain"] == pytest.approx(0.5)
    assert best["welfare_gain_percent"] == pytest.approx(0.5)
    assert best["fraction_change"] == pytest.approx(0.0)
    assert verdicts[(1, 3)]["e_w"] == 0.04
    assert run.read_status()["verdict"].startswith("DONE")


def test_verdict_reads_the_island_snapshots_too(tmp_path):
    run = _run_with_equilibria(tmp_path / "run")
    _single_runs(run, _fronts())
    island = sa.single_stage(run, 2, 2).folder / g.INTERMEDIATE / "mm_3"
    island.mkdir(parents=True)
    pd.DataFrame({"center 2 0": [0.1], "macro_welfare_R5MAF": [-90.0],
                  g.FRACTION: [0.5]}).to_csv(island / "5000.csv", index=False)
    assert cli.main(["verdict", "--run", str(run.path)]) == 0
    result = rf.read_json(run.path / "06_single/verdicts.json")
    (entry,) = [v for v in result["verdicts"] if (v["profile"], v["agent"]) == (2, 2)]
    assert entry["verdict"] == sa.FAIL and entry["n_points"] == 2


def test_verdict_needs_all_fifteen_runs(tmp_path):
    run = _run_with_equilibria(tmp_path / "run")
    fronts = _fronts()
    del fronts[(2, 4)]
    _single_runs(run, fronts)
    assert cli.main(["verdict", "--run", str(run.path)]) == rf.EXIT_FAILED
    assert not (run.path / "06_single/verdicts.json").exists()


# --------------------------------------------------------------------------------
# The array script: the last task runs the verdict
# --------------------------------------------------------------------------------
def test_the_last_array_task_runs_the_verdict_and_the_bundle(tmp_path):
    runs = tmp_path / "runs"
    run = _run_with_equilibria(runs / "gt")
    fronts = _fronts()
    del fronts[(1, 4)]  # task 9 = profile 1, agent 4, run for real below
    _single_runs(run, fronts)
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(("SLURM_", "OMPI_", "PMI_", "BORG_"))}
    env.update({"MOMA_REPO": str(moma_sites.REPO_ROOT), "MOMA_RUNS": str(runs),
                "MOMA_PY": sys.executable, "MOMA_MODULES": "", "MOMA_MPIRUN": "",
                "SLURM_ARRAY_TASK_ID": "9", "SINGLE_NFE": "20",
                "MOMA_OPT_ARGS": " ".join(TINY)})
    done = subprocess.run(["bash", str(moma_sites.REPO_ROOT / "analysis/hpc/"
                                      "single_agent_array.sh"), "gt"],
                          env=env, capture_output=True, text=True, timeout=900)
    assert done.returncode == 0, done.stdout[-3000:] + done.stderr[-3000:]
    assert (run.path / "06_single/profile_1/agent_4/DONE").exists()
    assert (run.path / "06_single/verdicts.json").exists()
    assert (run.path / "results_gt.tar.gz").exists()
    assert not (run.path / "06_single/.verdict_lock").exists()
