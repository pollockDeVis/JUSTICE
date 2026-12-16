"""
Fix 9: the JUSTICE model after a reset starts from the state of a new model.

In v1.1.0, JUSTICE.reset() reloads FaIR's gas partitions (the carbon-cycle state)
from data/input/fair/gas_partitions_array_default.npy, which differs slightly from
the state the model computes when it is built, so the first evaluation of a new
model differed from the later ones (global temperature from 2017 on, welfare by
about 5e-7 relative). reset(initial_state=True) restores the state of the new
model. The MOMA sites use it with the option model_reset = "initial_state"; the
default, and the NU paths, keep the v1.1.0 reset.
"""

import json
from pathlib import Path

import numpy as np
import pytest

import moma_sites
from justice.util.moma_options import ModelReset, MomaOptions

RERUN = json.loads(moma_sites.MOMA_CONFIG.read_text())["moma_options"]
FAIR_FILE = moma_sites.REPO_ROOT / "data/input/fair/gas_partitions_array_default.npy"


@pytest.fixture
def reset_models():
    moma_sites.reset_models()
    yield
    moma_sites.reset_models()


def _config(mode):
    return moma_sites.small_config({**RERUN, "model_reset": mode})


def _wrapper(config, seed):
    from justice.util.EMA_model_wrapper import model_wrapper_momadps

    objectives = np.array(model_wrapper_momadps(**moma_sites.momadps_kwargs(config, seed)))
    data = {k: np.array(v, copy=True)
            for k, v in model_wrapper_momadps.justice_instance.data.items()}
    return objectives, data


def _same(a, b):
    return all(np.array_equal(a[k], b[k], equal_nan=True) for k in a)


def test_the_option_defaults_to_the_v110_reset_and_the_rerun_opts_in():
    assert MomaOptions().model_reset == ModelReset.LEGACY.value
    assert MomaOptions.from_dict(RERUN).model_reset == ModelReset.INITIAL_STATE.value
    with pytest.raises(ValueError):
        MomaOptions(model_reset="fresh")


def test_reset_to_the_initial_state_restores_the_climate_state(reset_models):
    from justice.util.EMA_model_wrapper import model_wrapper_momadps

    config = _config("initial_state")
    _wrapper(config, 0)
    climate = model_wrapper_momadps.justice_instance.climate
    initial = np.array(climate._initial_gas_partitions, copy=True)
    _wrapper(config, 1)  # a run moves the state on
    assert not np.array_equal(climate.gas_partitions_array, initial)
    climate.reset(initial_state=True)
    np.testing.assert_array_equal(climate.gas_partitions_array, initial)
    start, co2 = climate.justice_start_index, [climate.co2_ffi_idx, climate.co2_idx]
    np.testing.assert_array_equal(climate.emissions_array[start:, 0, :, co2],
                                  climate._initial_co2_emissions)
    np.testing.assert_array_equal(
        climate.cumulative_emissions_array[start + 1:, 0, :, co2],
        climate._initial_co2_cumulative_emissions)


def test_the_default_reset_still_loads_the_stored_file(reset_models):
    from justice.util.EMA_model_wrapper import model_wrapper_momadps

    config = _config("legacy")
    _wrapper(config, 0)
    climate = model_wrapper_momadps.justice_instance.climate
    climate.reset()
    stored = np.load(FAIR_FILE)[:, climate.ensemble_indices, :, :]
    np.testing.assert_array_equal(climate.gas_partitions_array, stored)
    # and the stored state is not the one the model computes when it is built
    assert not np.array_equal(stored, climate._initial_gas_partitions)


@pytest.mark.parametrize("mode", ["legacy", "initial_state"])
def test_an_evaluation_after_a_reset_equals_the_first_one(mode, reset_models):
    """With initial_state every evaluation equals the first one of a new model,
    bit for bit, also after another policy; with legacy it does not (v1.1.0)."""
    config = _config(mode)
    first, first_data = _wrapper(config, 0)
    _wrapper(config, 3)
    again, again_data = _wrapper(config, 0)
    if mode == "initial_state":
        np.testing.assert_array_equal(again, first)
        assert _same(first_data, again_data)
    else:
        assert not np.array_equal(again, first)
        np.testing.assert_allclose(again, first, rtol=1e-5)


def test_the_single_agent_wrapper_is_reset_the_same_way(reset_models):
    from justice.util.EMA_model_wrapper import model_wrapper_momadps_single_agent

    config = _config("initial_state")

    def run(seed):
        return np.array(model_wrapper_momadps_single_agent(
            **moma_sites.single_agent_kwargs(config, 2, seed)))

    first = run(0)
    run(4)
    np.testing.assert_array_equal(run(0), first)


def _uniform_policy(config, bank, action):
    """The joint policy in which every region plays candidate `action`."""
    n_c, n_r, _ = moma_sites.rbf_lengths(config)
    policy = {}
    for m in range(bank.shape[0]):
        values = bank[m, action]
        for prefix, block in [("center", values[:n_c]), ("radii", values[n_c:n_c + n_r]),
                              ("weights", values[n_c + n_r:])]:
            for i, value in enumerate(block):
                policy[f"{prefix} {m} {i}"] = float(value)
    return policy


def test_the_game_sites_equal_a_new_model(reset_models):
    """A uniform profile is a joint policy. With initial_state the payoff table
    worker and the simulator, which reset before every profile, give the objectives
    the joint wrapper gives on a new model, bit for bit."""
    from justice.util import pareto_nash_search
    from justice.util.EMA_model_wrapper import model_wrapper_momadps
    from justice.util.pareto_nash_simulate import NashProfileSimulator

    config = _config("initial_state")
    bank = moma_sites.policy_bank(config)
    moma_sites.reset_models()
    kwargs = {**moma_sites.wrapper_constants(config), **_uniform_policy(config, bank, 3)}
    fresh = np.array(model_wrapper_momadps(**kwargs))

    moma_sites.reset_models()
    pareto_nash_search._init_worker(bank, config, moma_sites.SCENARIO,
                                    str(moma_sites.MAPPING_DIR))
    pareto_nash_search._simulate_profile((0, 1, 2, 3, 4))
    _, welfare, fraction = pareto_nash_search._simulate_profile((3,) * 5)
    np.testing.assert_array_equal(np.append(welfare, fraction), fresh)

    moma_sites.reset_models()
    simulator = NashProfileSimulator(policy_bank=bank, config=config,
                                     mapping_base_path=str(moma_sites.MAPPING_DIR))
    simulator.simulate((4, 3, 2, 1, 0))
    objectives, _ = simulator.simulate((3,) * 5)
    np.testing.assert_array_equal(np.array(objectives), fresh)


def test_the_nu_wrapper_keeps_the_v110_reset():
    source = (Path(moma_sites.REPO_ROOT) / "justice/util/EMA_model_wrapper.py").read_text()
    nu = source.split("def model_wrapper_emodps", 1)[1].split("\ndef ", 1)[0]
    assert "justice_instance.reset_model()" in nu
