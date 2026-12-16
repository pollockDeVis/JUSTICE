"""
Fix 3: the scaling bounds of the MOMA policy inputs (analysis/momadps_config.json).

With the v1.1.0 bounds (consumption 20 to 3500, temperature change -0.5 to 2.0) the
consumption input stayed between 0 and about 0.06 and the temperature-change input
covered about a seventh of [0, 1], so the policies responded almost only to the
temperature (known issue 1). The rerun bounds come from the ranges of the inputs.
"""

import json
import sys

import pytest

import moma_sites

sys.path.insert(0, str(moma_sites.REPO_ROOT / "analysis"))
import check_moma_input_scaling as scaling  # noqa: E402

RERUN_BOUNDS = {
    "min_temperature": 0.5,
    "max_temperature": 5.0,
    "min_temperature_change": -0.05,
    "max_temperature_change": 0.25,
    "consumption_min": 0.0,
    "consumption_max": 250.0,
}
V110_BOUNDS = {
    **RERUN_BOUNDS,
    "min_temperature_change": -0.5,
    "max_temperature_change": 2.0,
    "consumption_min": 20.0,
    "consumption_max": 3500.0,
}


def test_the_rerun_config_has_the_new_bounds():
    config = json.loads(moma_sites.MOMA_CONFIG.read_text())
    assert {k: config[k] for k in RERUN_BOUNDS} == RERUN_BOUNDS


@pytest.fixture(scope="module")
def report():
    """Coverage with no and with fast mitigation (two climate members)."""
    config = json.loads(moma_sites.MOMA_CONFIG.read_text())
    small = moma_sites.small_config(config.get("moma_options"))
    return scaling.check(small, {"rerun": RERUN_BOUNDS, "v1.1.0": V110_BOUNDS})


def test_each_input_covers_at_least_half_of_the_unit_interval(report):
    for name, c in report["bounds"]["rerun"].items():
        assert c["covered"] >= 0.5, (name, c)


def test_consumption_is_never_clipped_at_zero(report):
    c = report["bounds"]["rerun"]["consumption per capita"]
    assert c["at_0"] == 0.0 and c["at_1"] == 0.0


def test_the_v110_bounds_leave_two_inputs_almost_constant(report):
    old = report["bounds"]["v1.1.0"]
    assert old["consumption per capita"]["max"] < 0.1
    assert old["temperature change"]["covered"] < 0.1


def test_consumption_is_in_thousand_usd_per_person(report):
    """SSP2 macro consumption per capita runs from about 4 to 220 thousand USD."""
    for low, high in report["raw"]["consumption per capita"].values():
        assert 2.0 < low < 10.0 and 100.0 < high < 250.0
