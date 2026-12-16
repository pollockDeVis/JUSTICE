"""
B1: a pure rate of time preference per macro region (MOMA option
regional_time_preference).

Region r is discounted by 1 / (1 + rate_r) ** (timestep * i) in year index i, as
calculate_discount_rate does for the single rate of the welfare function. Without
the option (None) the regional welfare is computed exactly as in v1.1.0.
"""

import json

import numpy as np
import pytest

import moma_sites
from justice.util.moma_options import MomaOptions
from test_moma_options import SITES
from justice.welfare.social_welfare_function import (
    RegionalUtility,
    SocialWelfareFunction,
)

NAMES = ["R5ASIA", "R5LAM", "R5MAF", "R5OECD", "R5REF"]
G1 = {"R5ASIA": 0.0, "R5LAM": 0.0, "R5MAF": 0.0, "R5OECD": 0.015, "R5REF": 0.015}
UTILITIES = pytest.mark.parametrize("utility", ["linear", "isoelastic"])


@pytest.fixture(scope="module")
def welfare_function():
    """The UTILITARIAN welfare function of a MOMA model (two climate members)."""
    from justice.model import JUSTICE
    from justice.util.enumerations import Abatement, DamageFunction, Economy, WelfareFunction

    moma_sites.reset_models()
    config = moma_sites.small_config()
    model = JUSTICE(
        scenario=moma_sites.SCENARIO,
        economy_type=Economy.NEOCLASSICAL,
        damage_function_type=DamageFunction.KALKUHL,
        abatement_type=Abatement.ENERDATA,
        social_welfare_function=WelfareFunction.UTILITARIAN,
        stochastic_run=config["stochastic_run"],
        climate_ensembles=config["climate_ensemble_members"],
    )
    yield model.welfare_function
    moma_sites.reset_models()


@pytest.fixture
def consumption(welfare_function):
    """Macro consumption per capita (regions x years x SOWs), 4 to 200 thousand USD."""
    n_years = len(welfare_function.model_time_horizon)
    rng = np.random.default_rng(0)
    return rng.uniform(4.0, 200.0, size=(5, n_years, 2))


def _welfare(welfare_function, consumption, utility, rates=None):
    return welfare_function.calculate_spatially_disaggregated_welfare(
        consumption, utility=utility, regional_time_preference=rates
    )


def _v110(welfare_function, consumption, utility):
    """The v1.1.0 computation, step by step."""
    mean = welfare_function.states_aggregator(
        np.maximum(consumption, 1e-6), welfare_function.climate_ensembles, 0
    )
    if utility == "isoelastic":
        mean = welfare_function.utility_function(
            mean, welfare_function.elasticity_of_marginal_utility_of_consumption
        )
    discount = welfare_function.calculate_discount_rate(
        pure_rate_of_social_time_preference=0.015,
        model_time_horizon=welfare_function.model_time_horizon,
        timestep=welfare_function.timestep,
    )
    return np.sum((mean - 1) * discount[None, :], axis=1)


# --- the welfare function ----------------------------------------------------------
@UTILITIES
def test_none_is_the_v110_computation_bit_for_bit(welfare_function, consumption, utility):
    default = welfare_function.calculate_spatially_disaggregated_welfare(
        consumption, utility=utility
    )
    explicit_none = _welfare(welfare_function, consumption, utility, None)
    np.testing.assert_array_equal(default, _v110(welfare_function, consumption, utility))
    np.testing.assert_array_equal(explicit_none, default)


@UTILITIES
def test_the_welfare_rate_for_every_region_gives_the_same_values(
    welfare_function, consumption, utility
):
    same = _welfare(welfare_function, consumption, utility, [0.015] * 5)
    default = _welfare(welfare_function, consumption, utility)
    np.testing.assert_allclose(same, default, rtol=1e-12, atol=0)


@UTILITIES
def test_rate_zero_is_the_plain_sum(welfare_function, consumption, utility):
    rates = [0.015, 0.0, 0.015, 0.015, 0.015]
    got = _welfare(welfare_function, consumption, utility, rates)
    mean = welfare_function.states_aggregator(consumption, 2, 0)
    if utility == "isoelastic":
        mean = welfare_function.utility_function(mean, 1.45)
    assert got[1] == np.sum(mean[1] - 1)


@UTILITIES
def test_one_regions_rate_leaves_the_others_bit_identical(
    welfare_function, consumption, utility
):
    base = _welfare(welfare_function, consumption, utility, [0.015] * 5)
    for region in range(5):
        rates = [0.015] * 5
        rates[region] = 0.03
        changed = _welfare(welfare_function, consumption, utility, rates)
        others = [r for r in range(5) if r != region]
        np.testing.assert_array_equal(changed[others], base[others])
        assert changed[region] != base[region]


def test_a_lower_rate_weighs_the_future_more(welfare_function):
    n_years = len(welfare_function.model_time_horizon)
    rising = np.linspace(10.0, 100.0, n_years)[None, :, None] * np.ones((5, 1, 2))
    welfare = _welfare(welfare_function, rising, "linear", [0.0, 0.01, 0.015, 0.02, 0.03])
    assert np.all(np.diff(welfare) < 0)


def test_discount_factors_per_region(welfare_function):
    factors = SocialWelfareFunction.calculate_regional_discount_rate(
        [0.0, 0.015], welfare_function.model_time_horizon, welfare_function.timestep
    )
    assert factors.shape == (2, len(welfare_function.model_time_horizon))
    np.testing.assert_array_equal(factors[0], 1.0)
    np.testing.assert_allclose(factors[1, 10], 1.015 ** -10, rtol=1e-15)


def test_the_rates_must_match_the_regions(welfare_function, consumption):
    with pytest.raises(ValueError, match="one time preference rate per region"):
        _welfare(welfare_function, consumption, "linear", [0.015] * 4)


def test_unknown_utility_is_refused_with_rates(welfare_function, consumption):
    with pytest.raises(ValueError):
        _welfare(welfare_function, consumption, "log", [0.015] * 5)


# --- the option ------------------------------------------------------------------
def test_default_is_none():
    assert MomaOptions().regional_time_preference is None
    assert MomaOptions().regional_time_preference_rates(NAMES) is None


def test_rates_follow_the_region_order_not_the_key_order():
    reversed_keys = dict(reversed(list(G1.items())))
    options = MomaOptions.from_dict({"regional_time_preference": reversed_keys})
    np.testing.assert_array_equal(
        options.regional_time_preference_rates(NAMES), [0.0, 0.0, 0.0, 0.015, 0.015]
    )
    np.testing.assert_array_equal(
        options.regional_time_preference_rates(NAMES[::-1]), [0.015, 0.015, 0.0, 0.0, 0.0]
    )


def test_missing_or_unknown_region_names_are_refused():
    missing = MomaOptions(regional_time_preference={k: v for k, v in G1.items() if k != "R5REF"})
    with pytest.raises(ValueError, match="missing macro regions \\['R5REF'\\]"):
        missing.regional_time_preference_rates(NAMES)
    unknown = MomaOptions(regional_time_preference={**G1, "R5AFRICA": 0.0})
    with pytest.raises(ValueError, match="unknown names \\['R5AFRICA'\\]"):
        unknown.check_region_names(NAMES)
    with pytest.raises(ValueError, match="region names are needed"):
        MomaOptions(regional_time_preference=G1).regional_time_preference_rates(None)


def test_rates_by_position_or_invalid_values_are_refused():
    with pytest.raises(ValueError, match="must map macro-region names"):
        MomaOptions(regional_time_preference=[0.0, 0.0, 0.0, 0.015, 0.015])
    with pytest.raises(ValueError, match="not a valid rate"):
        MomaOptions(regional_time_preference={**G1, "R5REF": float("nan")})
    with pytest.raises(ValueError, match="not a valid rate"):
        MomaOptions(regional_time_preference={**G1, "R5REF": -1.0})


def test_the_option_survives_the_round_trip_through_json():
    options = MomaOptions.from_dict({"regional_time_preference": G1})
    assert MomaOptions.from_dict(json.loads(json.dumps(options.to_dict()))) == options


# --- the five MOMA sites ------------------------------------------------------------
class _Stop(Exception):
    pass


@pytest.fixture
def reset_models():
    moma_sites.reset_models()
    yield
    moma_sites.reset_models()


@pytest.mark.parametrize(
    "rates, expected",
    [(None, None), (G1, [0.0, 0.0, 0.0, 0.015, 0.015])],
    ids=["no option", "g1"],
)
@pytest.mark.parametrize("site", SITES, ids=lambda f: f.__name__.lstrip("_"))
def test_site_discounts_each_region_with_its_rate(
    site, rates, expected, monkeypatch, reset_models, tmp_path
):
    seen = []

    def spy(self, consumption_per_capita, utility="linear", regional_time_preference=None):
        seen.append(regional_time_preference)
        raise _Stop

    monkeypatch.setattr(SocialWelfareFunction, "calculate_spatially_disaggregated_welfare", spy)
    options = None if rates is None else {"regional_time_preference": rates}
    with pytest.raises(_Stop):
        site(moma_sites.small_config(options), tmp_path)
    (got,) = seen
    if expected is None:
        assert got is None
    else:
        np.testing.assert_array_equal(got, expected)


def test_site_with_an_unknown_region_name_fails_before_running(reset_models):
    from justice.util.pareto_nash_simulate import NashProfileSimulator

    config = moma_sites.small_config({"regional_time_preference": {**G1, "R5X": 0.0}})
    with pytest.raises(ValueError, match="unknown names"):
        NashProfileSimulator(
            policy_bank=moma_sites.policy_bank(config),
            config=config,
            scenario=moma_sites.SCENARIO,
            mapping_base_path=str(moma_sites.MAPPING_DIR),
        )


@UTILITIES
def test_g1_objectives_of_the_joint_wrapper(utility, reset_models):
    """End to end: with the welfare rate for every region the objectives equal those
    without the option to 1e-12; with g1's rates only ASIA, LAM and MAF change."""
    from justice.util.EMA_model_wrapper import model_wrapper_momadps

    def objectives(rates):
        options = {"regional_utility": utility}
        if rates is not None:
            options["regional_time_preference"] = rates
        moma_sites.reset_models()
        return np.array(model_wrapper_momadps(**moma_sites.momadps_kwargs(
            moma_sites.small_config(options))))

    none, same, g1 = objectives(None), objectives(dict.fromkeys(NAMES, 0.015)), objectives(G1)
    np.testing.assert_allclose(same, none, rtol=1e-12, atol=0)
    np.testing.assert_array_equal(g1[3:], same[3:])
    assert np.all(g1[:3] != same[:3])
