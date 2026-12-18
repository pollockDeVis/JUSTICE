"""rbf_radius_max: the upper bound of the RBF radii in the optimization levers."""

import numpy as np
import pytest

import moma_sites
import run_optimization as ro
from analysis.moma_pipeline import game as g
from justice.util.moma_options import MomaOptions
from run_optimization import SMALL_NUMBER

LENGTHS = (6, 6, 5)  # centers, radii, weights of one macro region


def bounds(levers):
    return (
        [lever.name for lever in levers],
        np.array([lever.lower_bound for lever in levers]),
        np.array([lever.upper_bound for lever in levers]),
    )


def v110_bounds(macro_idx):
    """The bounds as v1.1.0 builds them."""
    c, r, w = LENGTHS
    names = (
        [f"center {macro_idx} {i}" for i in range(c)]
        + [f"radii {macro_idx} {i}" for i in range(r)]
        + [f"weights {macro_idx} {i}" for i in range(w)]
    )
    lows = [-1.0] * c + [SMALL_NUMBER] * (r + w)
    return names, np.array(lows), np.ones(c + r + w)


def test_default_is_one_and_gives_the_v110_bounds():
    assert MomaOptions().rbf_radius_max == 1.0
    for macro_idx in (0, 3):
        names, lows, highs = bounds(ro._macro_levers(macro_idx, *LENGTHS, MomaOptions()))
        want_names, want_lows, want_highs = v110_bounds(macro_idx)
        assert names == want_names
        np.testing.assert_array_equal(lows, want_lows)
        np.testing.assert_array_equal(highs, want_highs)


def test_five_changes_only_the_radius_upper_bounds():
    _, lows, highs = bounds(ro._macro_levers(2, *LENGTHS, MomaOptions(rbf_radius_max=5.0)))
    names, want_lows, want_highs = v110_bounds(2)
    want_highs = want_highs.copy()
    is_radius = np.array([n.startswith("radii") for n in names])
    want_highs[is_radius] = 5.0
    np.testing.assert_array_equal(lows, want_lows)
    np.testing.assert_array_equal(highs, want_highs)


def test_the_joint_levers_of_the_pipeline_follow_the_option():
    base = g.levers(moma_sites.small_config())
    wide = g.levers(moma_sites.small_config({"rbf_radius_max": 5.0}))
    assert base[0] == wide[0]
    np.testing.assert_array_equal(base[1], wide[1])
    is_radius = np.array([n.startswith("radii") for n in base[0]])
    assert np.all(base[2][is_radius] == 1.0)
    assert np.all(wide[2][is_radius] == 5.0)
    np.testing.assert_array_equal(base[2][~is_radius], wide[2][~is_radius])
    assert np.all(base[1][is_radius] == SMALL_NUMBER)


@pytest.mark.parametrize("value", [0, 0.0, -1.0, float("nan"), float("inf")])
def test_invalid_values_raise(value):
    with pytest.raises(ValueError, match="rbf_radius_max"):
        MomaOptions(rbf_radius_max=value)


def test_round_trip_through_the_config_dict():
    options = MomaOptions(rbf_radius_max=5.0)
    assert options.to_dict()["rbf_radius_max"] == 5.0
    assert MomaOptions.from_dict(options.to_dict()) == options
    config = moma_sites.small_config({"rbf_radius_max": 2.5})
    assert MomaOptions.from_config(config).rbf_radius_max == 2.5
    assert MomaOptions.from_config(moma_sites.small_config()).rbf_radius_max == 1.0
