"""
MOMA options: every default is the v1.1.0 behavior, the rerun config opts in, and
every MOMA site applies the options of its config.
"""

import json

import numpy as np
import pandas as pd
import pytest

import moma_sites
from justice.util.emission_control_constraint import GrowthMode, StartMode
from justice.util.moma_options import (
    MAX_ANNUAL_GROWTH_RATE,
    MIN_EMISSION_CONTROL_RATE,
    MomaOptions,
    RbfParameterLayout,
)
from justice.welfare.social_welfare_function import RegionalUtility
from solvers.emodps.rbf import RBF

V110 = MomaOptions()
OPTED_IN = {
    "emission_control_start_mode": "clip",
    "emission_control_growth_mode": "capped",
    "rbf_parameter_layout": "named",
    "regional_utility": "isoelastic",
    "borg_seed_mode": "seed_plus_rank",
    "model_reset": "initial_state",
}


def test_defaults_are_the_v110_behavior():
    assert V110.emission_control_start_mode == StartMode.RESCALE.value
    assert V110.emission_control_growth_mode == GrowthMode.LEGACY.value
    assert V110.rbf_parameter_layout == RbfParameterLayout.LEGACY.value
    assert V110.regional_utility == RegionalUtility.LINEAR.value
    assert V110.borg_seed_mode == "none"
    assert V110.model_reset == "legacy"


def test_a_config_without_options_runs_as_v110():
    assert MomaOptions.from_config({}) == V110
    assert MomaOptions.from_config({"moma_options": {}}) == V110


def test_unknown_options_and_values_are_refused():
    with pytest.raises(ValueError, match="Unknown MOMA options"):
        MomaOptions.from_dict({"emission_control_start": "clip"})
    with pytest.raises(ValueError):
        MomaOptions.from_dict({"emission_control_start_mode": "clamp"})
    with pytest.raises(ValueError):
        MomaOptions.from_dict({"rbf_parameter_layout": "blocks"})


def test_the_rerun_config_opts_in():
    options = MomaOptions.from_config(json.loads(moma_sites.MOMA_CONFIG.read_text()))
    assert options == MomaOptions.from_dict(OPTED_IN)


# --- fix 1: emission control constraint ------------------------------------------
def test_constraint_has_the_moma_limits_and_the_chosen_rules():
    constraint = MomaOptions.from_dict(OPTED_IN).emission_control_constraint(10)
    assert constraint.max_annual_growth_rate == MAX_ANNUAL_GROWTH_RATE == 0.04
    assert constraint.min_emission_control_rate == MIN_EMISSION_CONTROL_RATE == 0.01
    assert constraint.emission_control_start_timestep == 10
    assert constraint.start_mode is StartMode.CLIP
    assert constraint.growth_mode is GrowthMode.CAPPED


# --- fix 2: RBF parameter layout -------------------------------------------------
def _policy_vector(rbf):
    (n_c,), (n_r,), (n_w,) = rbf.get_shape()
    return np.concatenate([
        np.linspace(-0.9, 0.9, n_c), np.linspace(0.1, 0.9, n_r), np.arange(1.0, n_w + 1)
    ])


def test_legacy_layout_passes_the_vector_to_set_decision_vars():
    rbf, reference = RBF(5, 3, 1), RBF(5, 3, 1)
    vector = _policy_vector(rbf)
    V110.set_rbf_policy(rbf, vector)
    reference.set_decision_vars(vector)
    for attribute in ["centers", "radii", "weights"]:
        np.testing.assert_array_equal(getattr(rbf, attribute), getattr(reference, attribute))


def test_named_layout_uses_the_blocks_as_named():
    rbf = RBF(5, 3, 1)
    vector = _policy_vector(rbf)
    MomaOptions(rbf_parameter_layout="named").set_rbf_policy(rbf, vector)
    np.testing.assert_array_equal(rbf.centers.ravel(), vector[:15])
    np.testing.assert_array_equal(rbf.radii.ravel(), vector[15:30])


def test_named_layout_refuses_a_vector_of_the_wrong_length():
    with pytest.raises(ValueError, match="policy values"):
        MomaOptions(rbf_parameter_layout="named").set_rbf_policy(RBF(5, 3, 1), np.ones(10))


# --- fix 4: regional welfare ----------------------------------------------------
class _WelfareFunction:
    def calculate_spatially_disaggregated_welfare(self, consumption_per_capita, utility):
        return utility


def test_regional_welfare_passes_the_utility_on():
    assert V110.regional_welfare(_WelfareFunction(), None) == "linear"
    assert MomaOptions(regional_utility="isoelastic").regional_welfare(
        _WelfareFunction(), None
    ) == "isoelastic"


# --------------------------------------------------------------------------------
# Every MOMA site applies the options of its config
# --------------------------------------------------------------------------------
class _Stop(Exception):
    """Raised by a spy, so a site stops once the spied step has run."""


@pytest.fixture
def reset_models():
    moma_sites.reset_models()
    yield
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
    pareto_nash_search._simulate_profile((0, 0, 0, 0, 0))


def _pareto_nash_simulate(config, tmp_path):
    from justice.util.pareto_nash_simulate import NashProfileSimulator

    NashProfileSimulator(
        policy_bank=moma_sites.policy_bank(config),
        config=config,
        scenario=moma_sites.SCENARIO,
        mapping_base_path=str(moma_sites.MAPPING_DIR),
    ).simulate((0, 0, 0, 0, 0))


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


def _first_agent_policy(site, config):
    """The policy vector each site should set first (agent 0, action 0)."""
    n_macro = len(moma_sites.macro_mapping()[1])
    seed = 1 if site is _single_agent_wrapper else 0  # the single agent's free policy
    return moma_sites.agent_vector(config, moma_sites.random_policy(config, n_macro, seed), 0)


SITES = [_momadps_wrapper, _single_agent_wrapper, _pareto_nash_search,
         _pareto_nash_simulate, _run_momadps_policy]
OPTIONS = pytest.mark.parametrize(
    "options", [None, OPTED_IN], ids=["no block (v1.1.0)", "opted in"]
)
SITE = pytest.mark.parametrize("site", SITES, ids=lambda f: f.__name__.lstrip("_"))


@OPTIONS
@SITE
def test_site_builds_its_constraint_from_the_config(
    site, options, monkeypatch, reset_models, tmp_path
):
    seen = []

    def spy(self, emission_control_start_timestep):
        seen.append(self)
        raise _Stop

    monkeypatch.setattr(MomaOptions, "emission_control_constraint", spy)
    with pytest.raises(_Stop):
        site(moma_sites.small_config(options), tmp_path)
    assert seen == [MomaOptions.from_dict(options)]


@OPTIONS
@SITE
def test_site_sets_its_rbfs_through_the_options(
    site, options, monkeypatch, reset_models, tmp_path
):
    seen = []

    def spy(self, rbf, decision_vars):
        seen.append((self, np.array(decision_vars, dtype=float)))
        raise _Stop

    monkeypatch.setattr(MomaOptions, "set_rbf_policy", spy)
    config = moma_sites.small_config(options)
    with pytest.raises(_Stop):
        site(config, tmp_path)
    (used_options, vector), = seen
    assert used_options == MomaOptions.from_dict(options)
    # the vector holds agent 0's centers, radii and weights in blocks (atol: one
    # value may differ in the last bit after run_momadps_policy's CSV round trip)
    np.testing.assert_allclose(vector, _first_agent_policy(site, config), rtol=0, atol=1e-15)


@OPTIONS
@SITE
def test_site_computes_regional_welfare_through_the_options(
    site, options, monkeypatch, reset_models, tmp_path
):
    """Also checks the unit: the macro consumption per capita a site passes is the
    population-weighted mean of the model's consumption per capita, which the
    global welfare receives (thousand USD per person)."""
    from justice.model import JUSTICE
    from justice.util.regional_configuration import aggregate_by_macro_region

    seen = []

    def spy(self, welfare_function, macro_consumption_per_capita, **kwargs):
        seen.append((self, np.array(macro_consumption_per_capita, copy=True)))
        raise _Stop

    monkeypatch.setattr(MomaOptions, "regional_welfare", spy)
    with pytest.raises(_Stop):
        site(moma_sites.small_config(options), tmp_path)
    (used_options, macro_cpc), = seen
    assert used_options == MomaOptions.from_dict(options)

    model = JUSTICE._instance
    region_to_macro, _ = moma_sites.macro_mapping()
    population = model.economy.get_population()
    weighted = aggregate_by_macro_region(
        model.data["consumption_per_capita"] * population, region_to_macro
    ) / aggregate_by_macro_region(population, region_to_macro)
    np.testing.assert_allclose(macro_cpc, weighted, rtol=1e-12)
