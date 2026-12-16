"""
Fix 7: the MOMA sites no longer call model.stepwise_evaluate every year and
model.evaluate() at the end. Both only compute welfare, which the MOMA objectives
do not use; the sites read model.data after model.stepwise_run instead.

Before and after the change (Dec 16, 2026), the objectives of all five sites for
three random policies, with and without the rerun options, and the simulator's
physical outputs were bit-identical. One evaluation of model_wrapper_momadps with
the 50 climate members of the config took 0.645 s before and about 0.57 s after
(median of 7); run_momadps_policy (all 1001 members) 17.8 s and 15.6 s.

These tests run each site with the old calls added back (a wrapper of
JUSTICE.stepwise_run that also calls stepwise_evaluate, and evaluate in the last
year) and check that the objectives stay identical.
"""

import json

import pytest

import moma_sites
from justice.util.moma_options import WELFARE_KEYS, model_outputs

RERUN = json.loads(moma_sites.MOMA_CONFIG.read_text())["moma_options"]
PROFILE = (1, 2, 3, 4, 0)


@pytest.fixture
def with_old_welfare_calls(monkeypatch):
    """Add back the welfare calls the sites made before fix 7."""
    from justice.model import JUSTICE

    stepwise_run = JUSTICE.stepwise_run

    def stepwise_run_then_evaluate(model, *args, **kwargs):
        result = stepwise_run(model, *args, **kwargs)
        timestep = kwargs.get("timestep", args[1] if len(args) > 1 else None)
        model.stepwise_evaluate(timestep=timestep)
        if timestep == len(model.time_horizon.model_time_horizon) - 1:
            model.evaluate()
        return result

    def enable():
        monkeypatch.setattr(JUSTICE, "stepwise_run", stepwise_run_then_evaluate)

    return enable


def _wrapper(config):
    from justice.util.EMA_model_wrapper import model_wrapper_momadps

    return list(model_wrapper_momadps(**moma_sites.momadps_kwargs(config, seed=5)))


def _single_agent(config):
    from justice.util.EMA_model_wrapper import model_wrapper_momadps_single_agent

    return [model_wrapper_momadps_single_agent(**moma_sites.single_agent_kwargs(config, 2, seed=5))]


def _pareto_search(config):
    from justice.util import pareto_nash_search

    pareto_nash_search._init_worker(
        moma_sites.policy_bank(config, seed=7), config, moma_sites.SCENARIO,
        str(moma_sites.MAPPING_DIR),
    )
    _, welfare, fraction = pareto_nash_search._simulate_profile(PROFILE)
    return list(welfare) + [fraction]


def _simulate(config):
    from justice.util.pareto_nash_simulate import NashProfileSimulator

    simulator = NashProfileSimulator(
        policy_bank=moma_sites.policy_bank(config, seed=7), config=config,
        scenario=moma_sites.SCENARIO, mapping_base_path=str(moma_sites.MAPPING_DIR),
    )
    objectives, _ = simulator.simulate(PROFILE)
    return list(objectives)


@pytest.mark.parametrize("options", [None, RERUN], ids=["v1.1.0", "rerun"])
@pytest.mark.parametrize("site", [_wrapper, _single_agent, _pareto_search, _simulate],
                         ids=lambda f: f.__name__.lstrip("_"))
def test_objectives_do_not_depend_on_the_skipped_welfare_calls(
    site, options, with_old_welfare_calls
):
    config = moma_sites.small_config(options)
    moma_sites.reset_models()
    without = site(config)
    moma_sites.reset_models()
    with_old_welfare_calls()
    with_calls = site(config)
    moma_sites.reset_models()
    assert without == with_calls


def test_simulator_returns_the_physical_outputs_without_welfare():
    from justice.util.pareto_nash_simulate import DEFAULT_DATASETS_TO_SAVE

    config = moma_sites.small_config(RERUN)
    moma_sites.reset_models()
    try:
        from justice.util.pareto_nash_simulate import NashProfileSimulator

        _, datasets = NashProfileSimulator(
            policy_bank=moma_sites.policy_bank(config), config=config,
            scenario=moma_sites.SCENARIO, mapping_base_path=str(moma_sites.MAPPING_DIR),
        ).simulate(PROFILE)
    finally:
        moma_sites.reset_models()
    assert set(DEFAULT_DATASETS_TO_SAVE) <= set(datasets)
    assert not set(WELFARE_KEYS) & set(datasets)


def test_model_outputs_drops_only_the_welfare_entries():
    class Model:
        data = {"emissions": 1, "global_temperature": 2, **{k: 0 for k in WELFARE_KEYS}}

    assert model_outputs(Model()) == {"emissions": 1, "global_temperature": 2}
