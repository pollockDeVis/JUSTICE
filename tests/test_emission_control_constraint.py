"""Tests for the start-year rule and the annual growth limit of the emission control rate."""

import numpy as np
import pytest

from justice.util.emission_control_constraint import (
    EmissionControlConstraint,
    GrowthMode,
    StartMode,
)

MAX_GROWTH = 0.04
MIN_RATE = 0.01


def make(start_mode=StartMode.RESCALE, growth_mode=GrowthMode.LEGACY, start=0):
    return EmissionControlConstraint(
        max_annual_growth_rate=MAX_GROWTH,
        emission_control_start_timestep=start,
        min_emission_control_rate=MIN_RATE,
        start_mode=start_mode,
        growth_mode=growth_mode,
    )


def constrain_two_years(first_year, second_year, growth_mode=GrowthMode.CAPPED):
    """Constrain two consecutive years for two regions, starting control in year 0."""
    constraint = make(growth_mode=growth_mode)
    # In the start year the rates are rescaled to [0.01, 0.04]
    constraint.constrain_emission_control_rate(np.array(first_year, dtype=float), 0)
    second = np.array(second_year, dtype=float)
    constrained = constraint.constrain_emission_control_rate(second, 1)
    return constrained.ravel(), second.ravel()


# --- defaults --------------------------------------------------------------------
def test_defaults_are_the_v110_rules():
    constraint = EmissionControlConstraint(
        max_annual_growth_rate=MAX_GROWTH, emission_control_start_timestep=0
    )
    assert constraint.start_mode is StartMode.RESCALE
    assert constraint.growth_mode is GrowthMode.LEGACY


def test_unknown_modes_are_refused():
    with pytest.raises(ValueError):
        make(start_mode="clamp")
    with pytest.raises(ValueError):
        make(growth_mode="annual")


def test_rates_are_zero_before_the_start_year():
    constraint = make(start=3)
    out = constraint.constrain_emission_control_rate(np.full((2, 4), 0.5), 1)
    np.testing.assert_array_equal(out, 0.0)


# --- start year ------------------------------------------------------------------
def test_rescale_maps_all_outputs_to_the_range_together():
    """v1.1.0: the lowest output starts at 1% and the highest at 4%."""
    out = make().constrain_emission_control_rate(np.array([[0.2, 0.3], [0.4, 0.5]]), 0)
    np.testing.assert_allclose(out, [[0.01, 0.02], [0.03, 0.04]])


def test_rescale_start_depends_on_the_other_regions():
    """v1.1.0 behavior (known issue 4): region 0 changes when region 1 does."""
    first = make().constrain_emission_control_rate(np.array([[0.3], [0.1], [0.5]]), 0)
    second = make().constrain_emission_control_rate(np.array([[0.3], [0.1], [0.9]]), 0)
    np.testing.assert_allclose([first[0, 0], second[0, 0]], [0.025, 0.0175])


def test_clip_start_rate_does_not_depend_on_the_other_regions():
    rng = np.random.default_rng(1)
    own_output = np.array([0.025, -0.3, 0.0, 0.5, 0.012])
    reference = None
    for _ in range(20):
        outputs = rng.uniform(-1.0, 2.0, size=(6, own_output.size))  # region x SOW
        outputs[0] = own_output
        start = make(start_mode=StartMode.CLIP).constrain_emission_control_rate(outputs, 0)
        reference = start[0] if reference is None else reference
        np.testing.assert_array_equal(start[0], reference)
    np.testing.assert_array_equal(reference, np.clip(own_output, MIN_RATE, MAX_GROWTH))


def test_clip_start_rates_stay_within_the_limits():
    outputs = np.array([[-1.0, 0.0, 0.005], [0.02, 0.04, 3.0]])
    out = make(start_mode=StartMode.CLIP).constrain_emission_control_rate(outputs, 0)
    np.testing.assert_allclose(out, [[0.01, 0.01, 0.01], [0.02, 0.04, 0.04]])


def test_clip_keeps_equal_outputs_as_they_are():
    """Rescaling sends equal outputs to 1%; clipping keeps them."""
    outputs = np.full((3, 2), 0.03)
    clipped = make(start_mode=StartMode.CLIP).constrain_emission_control_rate(outputs.copy(), 0)
    rescaled = make().constrain_emission_control_rate(outputs.copy(), 0)
    np.testing.assert_allclose(clipped, 0.03)
    np.testing.assert_allclose(rescaled, MIN_RATE)


# --- growth limit: capped (commit 7b7ba25) ---------------------------------------
def test_increases_below_the_cap_are_applied():
    constrained, _ = constrain_two_years([[0.0], [1.0]], [[0.03], [0.06]])
    np.testing.assert_allclose(constrained, [0.03, 0.06])


def test_increases_above_the_cap_are_capped():
    constrained, _ = constrain_two_years([[0.0], [1.0]], [[0.03], [0.20]])
    np.testing.assert_allclose(constrained, [0.03, 0.08])


def test_decreases_are_held():
    constrained, _ = constrain_two_years([[0.0], [1.0]], [[0.00], [0.05]])
    np.testing.assert_allclose(constrained, [0.01, 0.05])


def test_input_is_not_modified():
    _, second = constrain_two_years([[0.0], [1.0]], [[0.03], [0.20]])
    np.testing.assert_allclose(second, [0.03, 0.20])


# --- growth limit: legacy (v1.1.0) -----------------------------------------------
def test_legacy_keeps_the_rates_when_no_increase_hits_the_cap():
    """v1.1.0: increases below the cap are not applied in a year where no region
    and SOW would grow by more than the cap."""
    constrained, _ = constrain_two_years(
        [[0.0], [1.0]], [[0.03], [0.06]], growth_mode=GrowthMode.LEGACY
    )
    np.testing.assert_allclose(constrained, [0.01, 0.04])


def test_legacy_applies_the_rates_in_a_year_where_an_increase_hits_the_cap():
    constrained, second = constrain_two_years(
        [[0.0], [1.0]], [[0.03], [0.20]], growth_mode=GrowthMode.LEGACY
    )
    np.testing.assert_allclose(constrained, [0.03, 0.08])
    # v1.1.0 writes the capped values into the array it is given
    np.testing.assert_allclose(second, [0.03, 0.08])
