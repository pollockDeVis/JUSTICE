"""
Fix 4: regional welfare with declining marginal utility (MOMA known issue 3).

calculate_spatially_disaggregated_welfare sums the discounted (consumption per
capita - 1), that is linear utility. With utility "isoelastic" it applies the same
isoelastic utility as the global welfare (UTILITARIAN: elasticity 1.45), then the
same - 1 and discounting.
"""

import numpy as np
import pytest

import moma_sites
from justice.welfare.social_welfare_function import RegionalUtility

ELASTICITY = 1.45  # UTILITARIAN, config/default_parameters.py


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


def _discount(welfare_function):
    return welfare_function.calculate_discount_rate(
        pure_rate_of_social_time_preference=welfare_function.pure_rate_of_social_time_preference,
        model_time_horizon=welfare_function.model_time_horizon,
        timestep=welfare_function.timestep,
    )


def test_utilitarian_parameters(welfare_function):
    assert welfare_function.elasticity_of_marginal_utility_of_consumption == ELASTICITY
    assert welfare_function.pure_rate_of_social_time_preference == 0.015
    assert welfare_function.risk_aversion == 0


def test_linear_is_the_default_and_the_v110_form(welfare_function, consumption):
    expected = np.sum((consumption.mean(axis=2) - 1) * _discount(welfare_function)[None, :], axis=1)
    default = welfare_function.calculate_spatially_disaggregated_welfare(consumption)
    linear = welfare_function.calculate_spatially_disaggregated_welfare(consumption, utility="linear")
    np.testing.assert_array_equal(default, linear)
    np.testing.assert_allclose(default, expected, rtol=1e-12)


def test_isoelastic_applies_the_utility_before_discounting(welfare_function, consumption):
    mean = consumption.mean(axis=2)  # risk aversion 0: the states are averaged first
    utility = mean ** (1 - ELASTICITY) / (1 - ELASTICITY)
    expected = np.sum((utility - 1) * _discount(welfare_function)[None, :], axis=1)
    got = welfare_function.calculate_spatially_disaggregated_welfare(
        consumption, utility=RegionalUtility.ISOELASTIC
    )
    np.testing.assert_allclose(got, expected, rtol=1e-12)
    assert np.all(got < 0)  # negative with elasticity above 1; the objective is still maximized


def test_isoelastic_welfare_rises_with_consumption_at_a_declining_rate(welfare_function, consumption):
    def welfare(c):
        return welfare_function.calculate_spatially_disaggregated_welfare(c, utility="isoelastic")

    base, plus_one, plus_two = welfare(consumption), welfare(consumption + 1), welfare(consumption + 2)
    assert np.all(plus_one > base)
    assert np.all(plus_two - plus_one < plus_one - base)


def test_unknown_utility_is_refused(welfare_function, consumption):
    with pytest.raises(ValueError):
        welfare_function.calculate_spatially_disaggregated_welfare(consumption, utility="log")
