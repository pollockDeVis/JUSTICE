"""
B3: the post-processing stages of the MOMA pipeline: reference, candidates, payoff,
equilibria, convergence and bundle.

The game-theoretic part is checked three ways: against the payoff table of the
December 2026 runs (skipped when that file, which is not in git, is absent),
against a brute-force reading of the definitions on a synthetic 5^5 table, and on
hand-made cases for the focal-profile rules.
"""

import itertools
import json
import tarfile

import numpy as np
import pandas as pd
import pytest

import moma_sites
from analysis import pilot_epsilons as pe
from analysis.moma_pipeline import cli
from analysis.moma_pipeline import game as g
from analysis.moma_pipeline import optimization as opt
from analysis.moma_pipeline import postprocess as post
from analysis.moma_pipeline import runfolder as rf

DECEMBER_PAYOFF = (moma_sites.REPO_ROOT / "data/temporary/MOMA_DATA/200k/"
                   "PROCESSED_DATA_ECR_FIX/payoff_table_5x5x5x5x5.csv")
ACTIONS = post.ACTIONS
WELFARE = post.WELFARE_COLS
FRACTION = post.FRACTION


@pytest.fixture(autouse=True)
def rank_zero(monkeypatch):
    for name in ["OMPI_COMM_WORLD_RANK", "PMI_RANK", "SLURM_PROCID", "MPI_RANK"]:
        monkeypatch.delenv(name, raising=False)


# --------------------------------------------------------------------------------
# Helpers: run folders with synthetic archives
# --------------------------------------------------------------------------------
def _plane(n, seed, fraction=0.5):
    """n mutually nondominated objective rows: welfare on the plane sum = 1."""
    welfare = np.random.default_rng(seed).dirichlet(np.ones(5), size=n)
    return np.hstack([welfare, np.full((n, 1), fraction)])


def _archive(values, seed=0):
    """An archive: random levers (two of them suffice here) and the objectives."""
    levers = np.random.default_rng(seed).uniform(size=(len(values), 2))
    frame = pd.DataFrame(levers, columns=["center 0 0", "radii 0 0"])
    return pd.concat([frame, pd.DataFrame(values, columns=g.OBJECTIVES)], axis=1)


def _run_with_joint(tmp_path, seeds=(66, 555), epsilons=None):
    """A run folder whose joint runs left island snapshots and final archives."""
    run = rf.RunFolder(tmp_path / "run")
    run.path.mkdir()
    run.write_config({"epsilons": epsilons or [0.01] * 5 + [0.01],
                      "game": {"name": "gt", "seeds": list(seeds)}})
    for k, seed in enumerate(seeds):
        stage = opt.joint_stage(run, seed)
        for island in range(2):
            folder = stage.folder / g.INTERMEDIATE / f"mm_{island}"
            folder.mkdir(parents=True)
            _archive(_plane(5, 100 + k * 10 + island) * 0.5).to_csv(
                folder / "1000.csv", index=False)  # an earlier, dominated snapshot
            _archive(_plane(40, k * 10 + island)).to_csv(folder / "20000.csv",
                                                         index=False)
        _archive(_plane(30, 50 + k)).to_csv(stage.folder / g.FINAL_ARCHIVE, index=False)
        stage.done_path.touch()
    return run


# --------------------------------------------------------------------------------
# reference
# --------------------------------------------------------------------------------
def test_reference_merges_every_final_archive(tmp_path):
    run = _run_with_joint(tmp_path, epsilons=[0.05] * 5 + [0.01])
    assert cli.main(["reference", "--run", str(run.path)]) == 0
    folder = run.path / post.REFERENCE_DIR
    summary = rf.read_json(folder / "reference.json")
    assert summary["n_merged"] == 2 * (2 * 40 + 30)
    assert sorted(summary["archives"]) == [
        "seed_555/final", "seed_555/island_0", "seed_555/island_1",
        "seed_66/final", "seed_66/island_0", "seed_66/island_1"]
    merged = np.vstack([_plane(40, i) for i in (0, 1)] + [_plane(30, 50)]
                       + [_plane(40, i) for i in (10, 11)] + [_plane(30, 51)])
    front = g.read_archive(folder / post.FRONT)
    reference_set = g.read_archive(folder / post.REFERENCE_SET)
    assert len(front) == len(pe.nondominated(merged, [0.05] * 5 + [0.01]))
    assert len(reference_set) == len(pe.nondominated(merged, [0.005] * 5 + [0.001]))
    assert len(front) < len(reference_set) <= len(merged)
    assert summary["reference_epsilons"] == pytest.approx([0.005] * 5 + [0.001])
    assert set(front["seed"]) <= {66, 555}


def test_reference_needs_every_seed(tmp_path):
    run = _run_with_joint(tmp_path)
    opt.joint_stage(run, 555).done_path.unlink()
    assert cli.main(["reference", "--run", str(run.path)]) == rf.EXIT_FAILED
    assert run.read_status()["reference"].startswith("FAILED")


# --------------------------------------------------------------------------------
# candidates
# --------------------------------------------------------------------------------
def _clusters(n_per_cluster=6, spread=1e-4):
    """Five far-apart groups of nearly equal policies on the plane sum = 1."""
    centers = np.array([[0.6, 0.1, 0.1, 0.1, 0.1], [0.1, 0.6, 0.1, 0.1, 0.1],
                        [0.1, 0.1, 0.6, 0.1, 0.1], [0.1, 0.1, 0.1, 0.6, 0.1],
                        [0.1, 0.1, 0.1, 0.1, 0.6]])
    rng = np.random.default_rng(0)
    rows = []
    for center in centers:
        for _ in range(n_per_cluster):
            shift = rng.normal(scale=spread, size=5)
            rows.append(center + shift - shift.mean())  # stays on the plane
    return np.hstack([np.array(rows), np.full((len(rows), 1), 0.5)])


def _run_with_front(tmp_path, values):
    run = rf.RunFolder(tmp_path / "run")
    run.path.mkdir()
    run.write_config({"epsilons": [0.01] * 6, "game": {"name": "gt", "seeds": [66]}})
    stage = post.reference_stage(run)
    stage.folder.mkdir()
    _archive(values).to_csv(stage.folder / post.FRONT, index=False)
    stage.done_path.touch()
    return run


def test_candidates_takes_the_finest_filter_that_leaves_five(tmp_path):
    values = _clusters()
    run = _run_with_front(tmp_path, values)
    assert cli.main(["candidates", "--run", str(run.path)]) == 0
    folder = run.path / post.REFERENCE_DIR
    chosen = rf.read_json(folder / "filter.json")["chosen"]
    found = pe.coarse_filters(values)  # the notebook's filters
    assert chosen["welfare_share"] == min(f["welfare_share"] for f in found)
    finest = [f for f in found if f["welfare_share"] == chosen["welfare_share"]]
    assert chosen["fraction_epsilon"] == min(f["fraction_epsilon"] for f in finest)
    candidates = g.read_archive(folder / post.CANDIDATES)
    assert len(candidates) == 5
    assert sorted(np.argmax(candidates[g.WELFARE].to_numpy(), axis=1)) == [0, 1, 2, 3, 4]
    assert (folder / "DONE.candidates").exists() and (folder / "DONE").exists()


def test_the_grid_agrees_with_pilot_epsilons_coarse_filters():
    values = _clusters(n_per_cluster=3, spread=5e-3)
    grid = post.coarse_filter_grid(values)
    five = grid[grid["count"] == 5]
    expected = pe.coarse_filters(values)
    assert [(r.welfare_share, r.fraction_epsilon, r.rows) for r in five.itertuples()] == [
        (f["welfare_share"], f["fraction_epsilon"], f["rows"]) for f in expected]


def test_choose_filter_prefers_the_smallest_share_then_step():
    grid = pd.DataFrame({"welfare_share": [0.1, 0.05, 0.05, 0.2],
                         "fraction_epsilon": [0.02, 0.1, 0.04, 0.02],
                         "count": [5, 5, 5, 4]})
    chosen = post.choose_filter(grid)
    assert (chosen["welfare_share"], chosen["fraction_epsilon"]) == (0.05, 0.04)
    assert post.choose_filter(grid.assign(count=4)) is None


def test_no_filter_with_five_needs_a_decision(tmp_path):
    run = _run_with_front(tmp_path, _plane(3, 0))
    assert cli.main(["candidates", "--run", str(run.path)]) == rf.EXIT_NEEDS_DECISION
    folder = run.path / post.REFERENCE_DIR
    assert run.read_status()["candidates"].startswith("NEEDS_DECISION")
    grid = pd.read_csv(folder / "filter_grid.csv", index_col=0)
    assert grid.shape == (len(pe.COARSE_WELFARE_SHARES), len(pe.COARSE_FRACTION_EPSILONS))
    assert not (folder / post.CANDIDATES).exists()
    assert not (folder / "DONE.candidates").exists()


def test_rows_named_by_hand_settle_a_needs_decision(tmp_path):
    run = _run_with_front(tmp_path, _plane(8, 3))  # no coarse filter leaves five
    assert cli.main(["candidates", "--run", str(run.path)]) == rf.EXIT_NEEDS_DECISION
    rows = [0, 2, 4, 6, 7]
    assert cli.main(["candidates", "--run", str(run.path), "--rows", *map(str, rows)]) == 0
    folder = run.path / post.REFERENCE_DIR
    front = g.read_archive(folder / post.FRONT)
    candidates = g.read_archive(folder / post.CANDIDATES)
    pd.testing.assert_frame_equal(candidates, front.iloc[rows].reset_index(drop=True))
    chosen = rf.read_json(folder / "filter.json")["chosen"]
    assert chosen["rows"] == rows and chosen["by_hand"] is True
    assert run.read_status()["candidates"].startswith("DONE")
    assert rf.read_json(run.path / "manifest.json")["stages"]["candidates"]["arguments"] == {
        "rows": rows}


@pytest.mark.parametrize("rows", [[0, 1, 2, 3], [0, 1, 2, 3, 3], [0, 1, 2, 3, 12]])
def test_rows_by_hand_must_be_five_different_rows_of_the_front(tmp_path, rows):
    run = _run_with_front(tmp_path, _plane(12, 1))
    argv = ["candidates", "--run", str(run.path), "--rows", *map(str, rows)]
    if len(rows) != 5:
        with pytest.raises(SystemExit):  # argparse: --rows takes five
            cli.main(argv)
        return
    assert cli.main(argv) == rf.EXIT_FAILED
    assert not (run.path / post.REFERENCE_DIR / "DONE.candidates").exists()


# --------------------------------------------------------------------------------
# payoff
# --------------------------------------------------------------------------------
def _synthetic_payoff(seed=0):
    """A 5^5 payoff table with random welfare and fractions on the 0.02 grid."""
    rng = np.random.default_rng(seed)
    profiles = np.array(list(itertools.product(range(5), repeat=5)))
    welfare = rng.normal(size=(len(profiles), 5))
    fraction = rng.integers(15, 35, size=len(profiles)) * 0.02
    table = pd.DataFrame(profiles, columns=ACTIONS)
    table[WELFARE] = welfare
    table[FRACTION] = fraction
    return table


def test_payoff_stage_sorts_the_rows_and_keeps_their_text(tmp_path, monkeypatch):
    from justice.util import pareto_nash_search

    run = rf.RunFolder(tmp_path / "run")
    run.path.mkdir()
    run.write_config({"game": {"name": "gt", "seeds": [66]}})
    candidates = post.candidates_stage(run)
    candidates.folder.mkdir()
    (candidates.folder / post.CANDIDATES).write_text("x\n")
    candidates.done_path.touch()
    calls = {}
    shuffled = _synthetic_payoff().sample(frac=1.0, random_state=1)

    def fake_table(**kwargs):
        calls.update(kwargs)
        shuffled.to_csv(kwargs["out_csv_path"], index=False)

    monkeypatch.setattr(pareto_nash_search, "run_5pow5_payoff_table", fake_table)
    assert cli.main(["payoff", "--run", str(run.path), "--workers", "7"]) == 0
    assert calls["n_workers"] == 7
    assert calls["config_path"] == str(run.config_path)
    assert calls["policy_csv_path"] == str(candidates.folder / post.CANDIDATES)
    written = (run.path / post.GAME_DIR / post.PAYOFF).read_text().splitlines()
    original = shuffled.to_csv(index=False).splitlines()
    assert written[0] == original[0] and sorted(written[1:]) == sorted(original[1:])
    profiles = [tuple(int(v) for v in line.split(",")[:5]) for line in written[1:]]
    assert profiles == sorted(profiles) == list(itertools.product(range(5), repeat=5))


# --------------------------------------------------------------------------------
# equilibria: the game
# --------------------------------------------------------------------------------
def _brute_force(table):
    """Pareto-Nash and undominated equilibria straight from the definitions."""
    payoff = {tuple(r[ACTIONS]): (r[WELFARE].to_numpy(float), r[FRACTION])
              for _, r in table.iterrows()}

    def dominates(a, b):  # (welfare, fraction) a dominates b for one agent
        return a[0] >= b[0] and a[1] <= b[1] and (a[0] > b[0] or a[1] < b[1])

    equilibria = []
    for profile, (welfare, fraction) in payoff.items():
        stable = True
        for i in range(5):
            for deviation in range(5):
                other = list(profile)
                other[i] = deviation
                w2, f2 = payoff[tuple(other)]
                if dominates((w2[i], f2), (welfare[i], fraction)):
                    stable = False
        if stable:
            equilibria.append(profile)
    undominated = []
    for p in equilibria:
        wp, fp = payoff[p]
        beaten = any(
            np.all(payoff[q][0] >= wp) and payoff[q][1] <= fp
            and (np.any(payoff[q][0] > wp) or payoff[q][1] < fp)
            for q in equilibria if q != p)
        if not beaten:
            undominated.append(p)
    return equilibria, undominated


def test_pareto_nash_table_matches_the_definitions(tmp_path):
    table = _synthetic_payoff(seed=3)
    path = tmp_path / "payoff.csv"
    table.to_csv(path, index=False)
    pn = post.pareto_nash_table(path)
    equilibria, undominated = _brute_force(table)
    assert [tuple(r) for r in pn[ACTIONS].to_numpy()] == equilibria  # table order
    assert len(equilibria) > 5
    got = [tuple(r) for r in pn.loc[pn.is_undominated_equilibrium, ACTIONS].to_numpy()]
    assert got == undominated
    assert list(pn.index) == list(range(len(pn)))
    np.testing.assert_array_equal(
        table.loc[pn["payoff_row"], ACTIONS].to_numpy(), pn[ACTIONS].to_numpy())


def _pn(rows):
    """A hand-made table of equilibria: (actions, fraction, undominated)."""
    frame = pd.DataFrame([list(a) + [0.0] * 5 + [f, u] for a, f, u in rows],
                         columns=ACTIONS + WELFARE + [FRACTION,
                                                      "is_undominated_equilibrium"])
    frame["payoff_row"] = range(100, 100 + len(rows))
    return frame


def test_focal_profiles_uniform_lowest_and_highest():
    pn = _pn([((0, 1, 2, 3, 4), 0.50, True), ((3, 3, 3, 3, 3), 0.48, True),
              ((1, 1, 1, 1, 1), 0.44, True), ((2, 2, 2, 2, 2), 0.40, False),
              ((0, 0, 1, 1, 2), 0.38, True), ((4, 4, 3, 3, 2), 0.60, True),
              ((4, 3, 3, 3, 2), 0.60, True)])
    focal = post.focal_profiles(pn)
    assert [p["row"] for p in focal["profiles"]] == [2, 4, 5]
    assert focal["uniform_in_pn_star"] == 1 and focal["n_uniform_in_pn_star"] == 2
    assert focal["profiles"][0]["actions"] == [1, 1, 1, 1, 1]  # the lower fraction
    assert focal["profiles"][2]["payoff_row"] == 105  # first row of the tie at 0.60


def test_without_a_uniform_profile_the_median_one_is_taken():
    pn = _pn([((0, 1, 2, 3, 4), 0.50, True), ((0, 1, 2, 3, 3), 0.46, True),
              ((1, 1, 1, 1, 1), 0.44, False), ((4, 1, 2, 3, 4), 0.42, True),
              ((2, 1, 2, 3, 4), 0.46, True), ((3, 1, 2, 3, 4), 0.38, True)])
    focal = post.focal_profiles(pn)
    # undominated fractions 0.50, 0.46, 0.42, 0.46, 0.38: median 0.46, rows 1 and 4
    assert focal["uniform_in_pn_star"] == 0
    assert [p["row"] for p in focal["profiles"]] == [1, 5, 0]
    assert "median" in focal["profiles"][0]["rule"]


def test_indicators_count_the_game(tmp_path):
    table = _synthetic_payoff(seed=3)
    table.loc[table[ACTIONS].nunique(axis=1) == 1, FRACTION] = 0.1  # uniform: best
    path = tmp_path / "payoff.csv"
    table.to_csv(path, index=False)
    pn = post.pareto_nash_table(path)
    indicators = post.game_indicators(table, pn)
    equilibria, undominated = _brute_force(table)
    assert indicators["I1"] == {"profiles": 3125, "pareto_nash": len(equilibria),
                                "undominated": len(undominated)}
    fractions = table.set_index(ACTIONS).loc[undominated, FRACTION].to_numpy()
    assert indicators["I2"]["median_fraction"] == pytest.approx(np.median(fractions))
    assert indicators["I2"]["below_0.5"] == int((fractions < 0.5).sum())
    for entry in indicators["I4"]["uniform_profiles"]:
        k = entry["candidate"]
        assert entry["pareto_nash"] == ((k,) * 5 in equilibria)
        assert entry["undominated"] == ((k,) * 5 in undominated)


@pytest.mark.skipif(not DECEMBER_PAYOFF.is_file(), reason="payoff table not in git")
def test_acceptance_on_the_december_payoff_table():
    pn = post.pareto_nash_table(DECEMBER_PAYOFF)
    indicators = post.game_indicators(pd.read_csv(DECEMBER_PAYOFF), pn)
    focal = post.focal_profiles(pn)
    assert indicators["I1"] == {"profiles": 3125, "pareto_nash": 99, "undominated": 80}
    assert indicators["I2"] == {"min_fraction": pytest.approx(0.38),
                                "median_fraction": pytest.approx(0.48),
                                "max_fraction": pytest.approx(0.60), "below_0.5": 47}
    assert [(p["row"], p["actions"]) for p in focal["profiles"]] == [
        (98, [4, 4, 4, 4, 4]), (10, [0, 1, 4, 3, 2]), (58, [3, 3, 3, 2, 0])]
    assert focal["uniform_in_pn_star"] == 1


# --------------------------------------------------------------------------------
# equilibria: indicator I3 and the simulations, with the model
# --------------------------------------------------------------------------------
def test_capacity_based_rule():
    names = ["R5ASIA", "R5LAM", "R5MAF", "R5OECD", "R5REF"]
    assert post.capacity_based([0.3, 0.2, 0.1, 0.5, 0.4], names)
    assert post.capacity_based([0.3, 0.2, 0.25, 0.4, 0.5], names)  # 2nd, 2nd lowest
    assert not post.capacity_based([0.6, 0.55, 0.1, 0.5, 0.4], names)  # OECD 3rd
    assert not post.capacity_based([0.3, 0.05, 0.31, 0.5, 0.4], names)  # MAF 3rd


def test_abatement_shares_sum_over_regions_before_dividing():
    region_to_macro = np.array([0, 0, 1])
    cost = np.array([[[1.0, 3.0]], [[1.0, 1.0]], [[2.0, 2.0]]])  # region x year x SOW
    output = np.array([[[10.0, 10.0]], [[30.0, 10.0]], [[4.0, 8.0]]])
    shares = post.abatement_shares({"abatement_cost": cost,
                                    "gross_economic_output": output},
                                   region_to_macro, slice(0, 1))
    np.testing.assert_allclose(shares, [(2 / 40 + 4 / 20) / 2, (2 / 4 + 2 / 8) / 2])


def _small_config():
    options = json.loads(moma_sites.MOMA_CONFIG.read_text())["moma_options"]
    config = moma_sites.small_config(options)
    config["game"] = {"name": "gt", "seeds": [66], "islands": 5,
                      "nfe_per_island": 10, "pilot_nfe_per_island": 10}
    return config


@pytest.fixture(scope="module")
def game_run(tmp_path_factory):
    """A run folder up to the payoff table: five random policies as candidates
    (two climate members) and a synthetic payoff table, then the equilibria stage."""
    run = rf.RunFolder(tmp_path_factory.mktemp("game") / "run")
    run.path.mkdir()
    config = _small_config()
    run.write_config(config)
    candidates = post.candidates_stage(run)
    candidates.folder.mkdir()
    g.random_policies(config, 5, seed=4).to_csv(candidates.folder / post.CANDIDATES,
                                                index=False)
    candidates.done_path.touch()
    payoff = post.payoff_stage(run)
    payoff.folder.mkdir()
    table = _synthetic_payoff(seed=3)
    table.loc[table[ACTIONS].nunique(axis=1) == 1, FRACTION] = 0.1
    table.to_csv(payoff.folder / post.PAYOFF, index=False)
    payoff.done_path.touch()
    code = cli.main(["equilibria", "--run", str(run.path)])
    g.reset_models()
    return run, code


def test_equilibria_stage_writes_its_outputs(game_run):
    run, code = game_run
    assert code == 0
    folder = run.path / post.GAME_DIR
    pn = pd.read_csv(folder / post.PARETO_NASH)
    focal = rf.read_json(folder / post.FOCAL)
    indicators = rf.read_json(folder / "indicators.json")
    assert indicators["I1"]["pareto_nash"] == len(pn)
    assert indicators["I3"]["n_undominated"] == int(pn.is_undominated_equilibrium.sum())
    rows = [p["row"] for p in focal["profiles"]]
    assert indicators["focal_rows"] == rows
    for row in set(rows):
        meta = json.loads((folder / post.SIMULATIONS /
                           f"meta_nash_profile_{row}.json").read_text())
        assert meta["actions"] == pn.loc[row, ACTIONS].astype(int).tolist()
        for key in ["emissions", "abatement_cost", "gross_economic_output"]:
            assert (folder / post.SIMULATIONS / f"{key}_nash_profile_{row}.npy").exists()


def test_indicator_i3_matches_a_direct_simulation(game_run):
    from justice.util.pareto_nash_simulate import (
        NashProfileSimulator,
        build_policy_bank_from_5row_csv,
    )

    run, _ = game_run
    indicators = rf.read_json(run.path / post.GAME_DIR / "indicators.json")
    first = indicators["I3"]["equilibria"][0]
    bank, config = build_policy_bank_from_5row_csv(
        str(run.path / post.REFERENCE_DIR / post.CANDIDATES), str(run.config_path), 5)
    g.reset_models()
    simulator = NashProfileSimulator(policy_bank=bank, config=config)
    _, datasets = simulator.simulate(tuple(first["actions"]))
    g.reset_models()
    years = slice(10, 86)  # 2025 to 2100 with the 2015 start and a 1-year step
    cost = sum(datasets["abatement_cost"][simulator.region_to_macro == 3][:, years, :])
    output = sum(datasets["gross_economic_output"][simulator.region_to_macro == 3]
                 [:, years, :])
    assert first["shares"]["R5OECD"] == pytest.approx(float((cost / output).mean()),
                                                      rel=1e-12)
    assert all(0 < share < 1 for share in first["shares"].values())


def test_equilibria_skips_when_done(game_run):
    run, _ = game_run
    before = (run.path / post.GAME_DIR / "indicators.json").stat().st_mtime_ns
    assert cli.main(["equilibria", "--run", str(run.path)]) == 0
    assert (run.path / post.GAME_DIR / "indicators.json").stat().st_mtime_ns == before


# --------------------------------------------------------------------------------
# convergence and bundle
# --------------------------------------------------------------------------------
def test_convergence_stub_keeps_the_snapshots(tmp_path):
    run = _run_with_joint(tmp_path)
    before = sorted(p for p in run.path.rglob("*.csv"))
    assert cli.main(["convergence", "--run", str(run.path)]) == 0
    assert (run.path / post.CONVERGENCE_DIR / "DONE").exists()
    assert sorted(p for p in run.path.rglob("*.csv")) == before


def test_bundle_holds_the_small_files_and_is_always_rebuilt(tmp_path):
    run = _run_with_joint(tmp_path, seeds=(66,))
    big = run.path / post.GAME_DIR / "big.npy"
    big.parent.mkdir()
    big.write_bytes(b"0" * post.BUNDLE_MAX_BYTES)
    assert cli.main(["bundle", "--run", str(run.path)]) == 0
    target = run.path / "results_gt.tar.gz"
    with tarfile.open(target) as tar:
        names = tar.getnames()
    assert "run/config.json" in names and "run/02_joint/seed_66/DONE" in names
    assert "run/04_game/big.npy" not in names
    assert "run/results_gt.tar.gz" not in names
    (run.path / "later.json").write_text("{}")
    assert cli.main(["bundle", "--run", str(run.path)]) == 0
    with tarfile.open(target) as tar:
        assert "run/later.json" in tar.getnames()
