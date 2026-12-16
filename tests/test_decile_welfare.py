"""
B5: welfare over income deciles within the macro regions
(justice/welfare/decile_welfare.py, MomaOptions.regional_inequality_aversion).

The deciles are computed from the model outputs after a run, as RICE50x
mod_inequality.gms does; the model dynamics do not change. Without the option, and
for a region with aversion 0, the regional welfare is the existing one.
"""

import json

import numpy as np
import pandas as pd
import pytest

import moma_sites
from justice.util.moma_options import DECILE_OPTIONS_WITHOUT_DEFAULT, MomaOptions
from justice.welfare import decile_welfare as dw
from test_moma_options import SITES

NAMES = ["R5ASIA", "R5LAM", "R5MAF", "R5OECD", "R5REF"]
AVERSION = {"R5ASIA": 2.0, "R5LAM": 2.0, "R5MAF": 2.0, "R5OECD": 0.0, "R5REF": 0.0}
# test values only: the decile options have no default on purpose
DECILES = {"regional_inequality_aversion": AVERSION, "damage_income_elasticity": 0.7,
           "damage_gain_income_elasticity": 1.0, "decile_floor_rebalancing": False}
SETTINGS = dw.DecileSettings(damage_income_elasticity=0.7,
                             damage_gain_income_elasticity=1.0)


def _rerun_options(**extra):
    return {**json.loads(moma_sites.MOMA_CONFIG.read_text())["moma_options"], **extra}


@pytest.fixture(scope="module")
def run():
    """A MOMA run (two climate members, rerun options): the objectives, the model."""
    from justice.util.EMA_model_wrapper import model_wrapper_momadps

    moma_sites.reset_models()
    config = moma_sites.small_config(_rerun_options())
    objectives = np.array(model_wrapper_momadps(**moma_sites.momadps_kwargs(config)))
    model = model_wrapper_momadps.justice_instance
    yield objectives, model
    moma_sites.reset_models()


@pytest.fixture(scope="module")
def raw_table():
    return pd.read_csv(dw.DEFAULT_SHARES_FILE, float_precision="round_trip")


# --------------------------------------------------------------------------------
# Shares and weights
# --------------------------------------------------------------------------------
def test_shares_follow_the_region_list_and_sum_to_one(run, raw_table):
    _, model = run
    economy = model.economy
    shares = dw.load_decile_shares(economy.region_list, economy.model_time_horizon)
    assert shares.shape == (57, 286, 10)
    np.testing.assert_allclose(shares.sum(axis=-1), 1.0, rtol=0, atol=1e-14)
    # at a data year: the raw values divided by their sum
    raw = raw_table.query("region == 'sui' and year == 2015").sort_values("decile")
    assert raw["share"].sum() == pytest.approx(1.0548, abs=1e-4)
    i = list(economy.region_list).index("sui")
    np.testing.assert_allclose(shares[i, 0], raw["share"] / raw["share"].sum(),
                               rtol=1e-15)


def test_shares_are_interpolated_and_held_after_2100(raw_table):
    years = np.arange(2015, 2301)
    shares = dw.load_decile_shares(["arg"], years)
    raw = raw_table[raw_table.region == "arg"].pivot(index="year", columns="decile",
                                                     values="share")
    expected = 0.6 * raw.loc[2015] + 0.4 * raw.loc[2020]  # 2017
    np.testing.assert_allclose(shares[0, 2], expected / expected.sum(), rtol=1e-14)
    np.testing.assert_array_equal(shares[0, years >= 2100], np.broadcast_to(
        shares[0, years == 2100], (201, 10)))


def test_shares_keep_their_order_as_given(raw_table):
    """The shares need not rise with the decile (136 of 1,026 region-years)."""
    data_years = np.arange(2015, 2101, 5)
    regions = sorted(raw_table.region.unique())
    shares = dw.load_decile_shares(regions, data_years)
    assert int((np.diff(shares, axis=-1) < 0).any(axis=-1).sum()) == 136


def test_weights_sum_to_one_and_follow_the_elasticity():
    shares = dw.load_decile_shares(["arg", "usa"], np.arange(2015, 2031))
    for e in [0.0, 0.6, 1.0, 1.7]:
        weights = dw.income_weights(shares, e)
        np.testing.assert_allclose(weights.sum(axis=-1), 1.0, rtol=0, atol=1e-14)
    np.testing.assert_allclose(dw.income_weights(shares, 1.0), shares, rtol=1e-14)
    np.testing.assert_allclose(dw.income_weights(shares, 0.0), 0.1, rtol=1e-14)
    # below 1 the poorest decile bears more than its income share
    assert np.all(dw.income_weights(shares, 0.6)[..., 0] > shares[..., 0])


def test_budolfson_elasticity_in_usd():
    np.testing.assert_allclose(dw.budolfson_elasticity([1000.0, 3000.0, 50000.0]),
                               [1.710, 1.453, 0.797], atol=5e-4)


def test_gdp_per_capita_is_in_usd(run):
    _, model = run
    economy = model.economy
    usd = dw.TRILLION_PER_MILLION_IN_USD * economy.gdp_array / economy.population_array
    usa = list(economy.region_list).index("usa")
    assert 30_000 < usd[usa, 0] < 80_000
    assert 300 < usd.min() and usd.max() < 1_000_000


# --------------------------------------------------------------------------------
# Decile consumption
# --------------------------------------------------------------------------------
def test_deciles_sum_to_the_regions_consumption(run):
    """Without the floor, sum over deciles of 0.1 pop c / 1e3 = SOW mean of
    consumption, including the regions with negative damages."""
    _, model = run
    weights = dw.model_weights(model, SETTINGS)
    population = model.economy.population_array
    c = dw.decile_consumption(model.data, population, weights)
    total = (0.1 * population[..., None] * c / 1e3).sum(axis=-1)
    np.testing.assert_allclose(total, model.data["consumption"].mean(axis=-1),
                               rtol=1e-10, atol=0)
    assert (model.data["economic_damage"] < 0).any()  # fin, nor, rus gain


def test_equal_shares_with_unit_elasticities_give_every_decile_the_mean(run):
    _, model = run
    shares = np.full((57, 286, 10), 0.1)
    weights = dw.decile_weights(
        shares, dw.DecileSettings(1.0, 1.0, abatement_income_elasticity=1.0),
        np.ones((57, 286)))
    population = model.economy.population_array
    c = dw.decile_consumption(model.data, population, weights)
    mean = 1e3 * model.data["consumption"].mean(axis=-1) / population
    np.testing.assert_allclose(c, np.broadcast_to(mean[..., None], c.shape), rtol=1e-12)


def test_gains_use_their_own_weights():
    shares = np.array([[[0.02, 0.03, 0.04, 0.06, 0.08, 0.09, 0.11, 0.13, 0.17, 0.27]]])
    population = np.array([[10.0]])
    data = {"gross_economic_output": np.array([[[100.0, 100.0]]]),
            "net_economic_output": np.array([[[103.0, 99.0]]]),
            "consumption": np.array([[[77.25, 74.25]]]),  # k = 0.75 in both SOWs
            "economic_damage": np.array([[[-3.0, 1.0]]]),
            "abatement_cost": np.array([[[0.0, 0.0]]])}
    weights = dw.decile_weights(shares, dw.DecileSettings(0.6, 1.0), np.ones((1, 1)))
    c = dw.decile_consumption(data, population, weights)
    w_dam = shares**0.6 / (shares**0.6).sum()
    gross, damage, gain = 0.75 * 100.0, 0.75 * 1.0 / 2, 0.75 * 3.0 / 2
    expected = 1e3 * (gross * shares - damage * w_dam + gain * shares) / (0.1 * 10.0)
    np.testing.assert_allclose(c, expected, rtol=1e-14)
    # with the damage elasticity for gains too, the signed damage is weighted once
    same = dw.decile_weights(shares, dw.DecileSettings(0.6, 0.6), np.ones((1, 1)))
    signed = 1e3 * (gross * shares - (damage - gain) * w_dam) / (0.1 * 10.0)
    np.testing.assert_allclose(dw.decile_consumption(data, population, same), signed,
                               rtol=1e-12)


def test_a_hand_computed_case_with_two_regions_three_years_two_sows():
    shares = np.zeros((2, 3, 10))
    shares[0] = np.linspace(0.05, 0.15, 10)
    shares[1] = 0.1
    population = np.array([[2.0, 2.0, 2.0], [6.0, 6.0, 6.0]])  # million
    ones = np.ones((2, 3, 2))
    net = np.stack([np.full((3, 2), 8.0), np.full((3, 2), 8.5)])
    data = {"gross_economic_output": 10.0 * ones,
            "net_economic_output": net,  # gross - damage - abatement
            "consumption": 0.75 * net,  # k = 0.75
            "economic_damage": np.stack([np.full((3, 2), 1.5), np.full((3, 2), 1.0)]),
            "abatement_cost": 0.5 * ones}
    weights = dw.decile_weights(shares, dw.DecileSettings(1.0, 1.0, 1.0), np.ones((2, 3)))
    c = dw.decile_consumption(data, population, weights)
    # region 0: (7.5 q - 1.125 q - 0.375 q) = 6 q per decile, / (0.1 * 2) * 1e3
    np.testing.assert_allclose(c[0, 1], 6.0 * shares[0, 1] / 0.2 * 1e3, rtol=1e-14)
    # region 1: 7.5 - 0.75 - 0.375 = 6.375 shared equally, / (0.1 * 6) * 1e3
    np.testing.assert_allclose(c[1, 2], 0.6375 / 0.6 * 1e3, rtol=1e-14)
    # EDE with aversion 2 over both regions (one macro region): a harmonic mean
    weights_pop = np.concatenate([np.full(10, 0.1 * 2 / 8), np.full(10, 0.1 * 6 / 8)])
    values = np.concatenate([c[0, 0], c[1, 0]])
    expected = 1 / np.sum(weights_pop / values)
    ede = dw.equally_distributed_equivalent(c, population, np.array([0, 0]), 0, 2.0)
    np.testing.assert_allclose(ede, expected, rtol=1e-14)
    # aversion 0: the population-weighted mean, = 1e3 * consumption / population
    ede0 = dw.equally_distributed_equivalent(c, population, np.array([0, 0]), 0, 0.0)
    np.testing.assert_allclose(ede0, 1e3 * (6.0 + 6.375) / 8.0, rtol=1e-14)


def test_the_ede_never_rises_with_the_aversion(run):
    _, model = run
    c = dw.model_decile_consumption(model, SETTINGS).consumption
    region_to_macro, _ = moma_sites.macro_mapping()
    population = model.economy.population_array
    for macro in range(5):
        edes = [dw.equally_distributed_equivalent(c, population, region_to_macro, macro, a)
                for a in [0.0, 0.5, 1.0, 1.5, 2.0, 5.0]]
        for lower, higher in zip(edes, edes[1:]):
            assert np.all(higher <= lower * (1 + 1e-12))


def test_aversion_zero_on_the_decile_path_gives_the_g0_objectives(run):
    """Forcing the decile path with aversion 0 and no floor: the welfare of the
    population-weighted mean of the deciles equals the G0 objective to 1e-9."""
    objectives, model = run
    settings = dw.DecileSettings(0.7, 1.0, consumption_floor=None)
    c = dw.model_decile_consumption(model, settings).consumption
    region_to_macro, _ = moma_sites.macro_mapping()
    ede = np.stack([dw.equally_distributed_equivalent(
        c, model.economy.population_array, region_to_macro, m, 0.0) for m in range(5)])
    welfare = model.welfare_function.calculate_welfare_of_equivalent_consumption(
        ede, utility="isoelastic")
    np.testing.assert_allclose(welfare, objectives[:5], rtol=1e-9, atol=0)


# --------------------------------------------------------------------------------
# Floor and rebalancing
# --------------------------------------------------------------------------------
def test_rebalancing_lifts_every_decile_and_keeps_the_total():
    c = np.array([[[0.1, 0.2, 0.3, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0],
                   [1.0] * 10]])
    out = dw.rebalance_to_floor(c, 0.5)
    np.testing.assert_allclose(out.sum(axis=-1), c.sum(axis=-1), rtol=1e-12)
    assert out.min() >= 0.5 - 1e-12
    np.testing.assert_array_equal(out[0, 1], c[0, 1])  # nothing below the floor
    above = c[0, 0] >= 1.0  # the deciles that were never below lose the same amount
    losses = (c[0, 0] - out[0, 0])[above]
    np.testing.assert_allclose(losses, losses[0], rtol=1e-9)


def test_rebalancing_where_the_mean_is_below_the_floor():
    c = np.array([[[0.1] * 9 + [0.2]]])
    floored, at_floor = dw.apply_floor(c, 0.5, rebalancing=True)
    np.testing.assert_array_equal(floored, 0.5)
    assert at_floor.all()


def test_floor_without_rebalancing_and_no_floor():
    c = np.array([[[0.1, 0.4, 0.6, 2.0, 0.0, 1.0, 1.0, 1.0, 1.0, -1.0]]])
    floored, at_floor = dw.apply_floor(c, 0.5, rebalancing=False)
    np.testing.assert_array_equal(floored, np.maximum(c, 0.5))
    np.testing.assert_array_equal(at_floor, c < 0.5)
    raw, none = dw.apply_floor(c, None, rebalancing=False)
    assert raw.min() == dw.SMALL_NUMBER and not none.any()


# --------------------------------------------------------------------------------
# The options
# --------------------------------------------------------------------------------
def test_decile_options_are_off_by_default_and_old_configs_still_load():
    options = MomaOptions.from_dict(_rerun_options())
    assert options.regional_inequality_aversion is None and not options.uses_deciles
    assert options.damage_income_elasticity is None
    assert options.decile_floor_rebalancing is None


@pytest.mark.parametrize("missing", DECILE_OPTIONS_WITHOUT_DEFAULT)
def test_the_decile_choices_must_be_given(missing):
    values = {key: value for key, value in DECILES.items() if key != missing}
    with pytest.raises(ValueError, match=missing):
        MomaOptions.from_dict(values)
    # not needed while no region has a positive aversion
    zero = {**values, "regional_inequality_aversion": dict.fromkeys(NAMES, 0.0)}
    assert not MomaOptions.from_dict(zero).uses_deciles


def test_decile_options_are_checked():
    for bad in [{"regional_inequality_aversion": {**AVERSION, "R5ASIA": -1}},
                {"abatement_income_elasticity": "rice"},
                {"decile_consumption_floor": 0.0},
                {"decile_floor_rebalancing": "yes"},
                {"damage_income_elasticity": float("nan")}]:
        with pytest.raises(ValueError):
            MomaOptions.from_dict({**DECILES, **bad})
    with pytest.raises(ValueError, match="unknown names"):
        MomaOptions.from_dict({**DECILES, "regional_inequality_aversion":
                               {**AVERSION, "R5X": 1.0}}).check_region_names(NAMES)
    options = MomaOptions.from_dict({**DECILES, "abatement_income_elasticity": 0.5})
    assert MomaOptions.from_dict(json.loads(json.dumps(options.to_dict()))) == options
    assert options.decile_settings().abatement_income_elasticity == 0.5


@pytest.fixture
def reset_models():
    moma_sites.reset_models()
    yield
    moma_sites.reset_models()


def test_only_regions_with_positive_aversion_change(reset_models):
    from justice.util.EMA_model_wrapper import model_wrapper_momadps

    def objectives(extra):
        moma_sites.reset_models()
        config = moma_sites.small_config(_rerun_options(**extra))
        return np.array(model_wrapper_momadps(**moma_sites.momadps_kwargs(config)))

    g0, deciles = objectives({}), objectives(DECILES)
    np.testing.assert_array_equal(deciles[3:], g0[3:])  # OECD, REF and the fraction
    assert np.all(deciles[:3] != g0[:3])
    assert np.all(deciles[:3] < g0[:3])  # inequality aversion lowers the welfare
    rates = {"regional_time_preference": dict.fromkeys(NAMES, 0.015)}
    with_rates = objectives({**DECILES, **rates})
    np.testing.assert_allclose(with_rates, deciles, rtol=1e-12)


class _Stop(Exception):
    pass


@pytest.mark.parametrize("site", SITES, ids=lambda f: f.__name__.lstrip("_"))
def test_every_site_computes_the_decile_welfare(site, monkeypatch, reset_models,
                                                tmp_path):
    from justice.model import JUSTICE

    seen = []

    def spy(model, settings):
        seen.append((model, settings))
        raise _Stop

    monkeypatch.setattr(dw, "model_decile_consumption", spy)
    with pytest.raises(_Stop):
        site(moma_sites.small_config(_rerun_options(**DECILES)), tmp_path)
    ((model, settings),) = seen
    assert model is JUSTICE._instance
    assert settings == MomaOptions.from_dict(DECILES).decile_settings()


# --------------------------------------------------------------------------------
# The floor diagnostic
# --------------------------------------------------------------------------------
def test_the_floor_diagnostic_counts_the_cells(monkeypatch):
    from analysis import check_decile_floor as check

    config = moma_sites.small_config(_rerun_options())
    settings = dw.DecileSettings(0.6, 1.0, consumption_floor=2.0,
                                 floor_rebalancing=True)
    report = check.check(config, settings, ["R5MAF"])
    model = check.run_policy(config, 0.0)
    c = dw.model_decile_consumption(model, settings)
    upto = np.asarray(model.economy.model_time_horizon) <= 2100
    region_to_macro, _ = moma_sites.macro_mapping()
    run = report["policies"]["no mitigation"]
    expected = c.raw[region_to_macro == 2][:, upto] < 2.0
    assert run["share_at_floor_gate_regions"] == pytest.approx(expected.mean())
    assert run["share_at_floor_all"] == pytest.approx((c.raw[:, upto] < 2.0).mean())
    assert report["gate"]["no_mitigation_share"] == run["share_at_floor_gate_regions"]
    assert run["binding"] and run["rebalanced_region_years"] > 0
    assert run["gain_region_years"]["R5OECD"] > 0
    moma_sites.reset_models()
