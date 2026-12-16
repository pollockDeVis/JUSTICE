"""
MOMA options: every default is the v1.1.0 behavior, the rerun config opts in, and
every MOMA site builds its emission control constraint from the config's options.
"""

import json

import pandas as pd
import pytest

import moma_sites
from justice.util.emission_control_constraint import GrowthMode, StartMode
from justice.util.moma_options import (
    MAX_ANNUAL_GROWTH_RATE,
    MIN_EMISSION_CONTROL_RATE,
    MomaOptions,
)

V110 = MomaOptions()
OPTED_IN = {"emission_control_start_mode": "clip", "emission_control_growth_mode": "capped"}


def test_defaults_are_the_v110_behavior():
    assert V110.emission_control_start_mode == StartMode.RESCALE.value
    assert V110.emission_control_growth_mode == GrowthMode.LEGACY.value


def test_a_config_without_options_runs_as_v110():
    assert MomaOptions.from_config({}) == V110
    assert MomaOptions.from_config({"moma_options": {}}) == V110


def test_unknown_options_and_values_are_refused():
    with pytest.raises(ValueError, match="Unknown MOMA options"):
        MomaOptions.from_dict({"emission_control_start": "clip"})
    with pytest.raises(ValueError):
        MomaOptions.from_dict({"emission_control_start_mode": "clamp"})


def test_constraint_has_the_moma_limits_and_the_chosen_rules():
    constraint = MomaOptions.from_dict(OPTED_IN).emission_control_constraint(10)
    assert constraint.max_annual_growth_rate == MAX_ANNUAL_GROWTH_RATE == 0.04
    assert constraint.min_emission_control_rate == MIN_EMISSION_CONTROL_RATE == 0.01
    assert constraint.emission_control_start_timestep == 10
    assert constraint.start_mode is StartMode.CLIP
    assert constraint.growth_mode is GrowthMode.CAPPED


def test_the_rerun_config_opts_in():
    options = MomaOptions.from_config(json.loads(moma_sites.MOMA_CONFIG.read_text()))
    assert options.emission_control_start_mode == "clip"
    assert options.emission_control_growth_mode == "capped"


# --------------------------------------------------------------------------------
# Every MOMA site uses the options of its config
# --------------------------------------------------------------------------------
class _ConstraintBuilt(Exception):
    """Raised by the spy, so a site stops once its constraint is built."""


@pytest.fixture
def built_with(monkeypatch):
    seen = []

    def spy(self, emission_control_start_timestep):
        seen.append(self)
        raise _ConstraintBuilt

    monkeypatch.setattr(MomaOptions, "emission_control_constraint", spy)
    moma_sites.reset_models()
    yield seen
    moma_sites.reset_models()


def _momadps_wrapper(config, tmp_path):
    from justice.util.EMA_model_wrapper import model_wrapper_momadps

    model_wrapper_momadps(**moma_sites.momadps_kwargs(config))


def _single_agent_wrapper(config, tmp_path):
    from justice.util.EMA_model_wrapper import model_wrapper_momadps_single_agent

    model_wrapper_momadps_single_agent(**moma_sites.single_agent_kwargs(config))


def _pareto_nash_search(config, tmp_path):
    from justice.util import pareto_nash_search

    pareto_nash_search._init_worker(
        moma_sites.policy_bank(config), config, moma_sites.SCENARIO, str(moma_sites.MAPPING_DIR)
    )


def _pareto_nash_simulate(config, tmp_path):
    from justice.util.pareto_nash_simulate import NashProfileSimulator

    NashProfileSimulator(
        policy_bank=moma_sites.policy_bank(config),
        config=config,
        scenario=moma_sites.SCENARIO,
        mapping_base_path=str(moma_sites.MAPPING_DIR),
    )


def _run_momadps_policy(config, tmp_path):
    from justice.util.output_data_processor import run_momadps_policy

    _, names = moma_sites.macro_mapping()
    policy_csv = tmp_path / "policy.csv"
    pd.DataFrame([moma_sites.random_policy(config, len(names))]).to_csv(policy_csv, index=False)
    run_momadps_policy(
        str(policy_csv),
        0,
        scenario=moma_sites.SCENARIO,
        config_path=str(moma_sites.write_config(tmp_path, config)),
        mapping_base_path=str(moma_sites.MAPPING_DIR),
    )


SITES = [_momadps_wrapper, _single_agent_wrapper, _pareto_nash_search,
         _pareto_nash_simulate, _run_momadps_policy]


@pytest.mark.parametrize("options", [None, OPTED_IN], ids=["no block (v1.1.0)", "opted in"])
@pytest.mark.parametrize("site", SITES, ids=lambda f: f.__name__.lstrip("_"))
def test_site_builds_its_constraint_from_the_config(site, options, built_with, tmp_path):
    with pytest.raises(_ConstraintBuilt):
        site(moma_sites.small_config(options), tmp_path)
    assert built_with == [MomaOptions.from_dict(options)]
