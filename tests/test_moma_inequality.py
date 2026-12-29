"""Check the between and within split of the Theil-L index."""

import numpy as np

from justice.util.moma_inequality import moma_half_burden, theil_l_components


def test_theil_l_components_add_up_to_the_total():
    consumption = np.random.default_rng(0).uniform(1.0, 20.0, size=(3, 10, 4))
    population = np.array([5.0, 20.0, 75.0])
    between, within = theil_l_components(consumption, population)

    share = np.repeat(population[:, None] / population.sum() / 10, 10, axis=1)[..., None]
    mean = (share * consumption).sum(axis=(0, 1))
    total = (share * np.log(mean / consumption)).sum(axis=(0, 1))
    np.testing.assert_allclose(between + within, total)


def test_theil_l_is_zero_for_equal_consumption():
    between, within = theil_l_components(np.full((2, 10), 4.0), np.array([1.0, 3.0]))
    np.testing.assert_allclose([between, within], 0.0, atol=1e-12)


def test_halves_rank_groups_by_consumption_per_person():
    # Two regions of equal size: every group of the second is richer than any of the first
    saved = {
        "gross": np.array([[[1.0], [10.0]]]),
        "weights_shares": np.full((2, 1, 10), 0.1),
        "abatement": np.array([[[0.1], [0.0]]]),
        "weights_abatement": np.full((2, 1, 10), 0.1),
        "damage": np.array([[[0.0], [2.0]]]),
        "gain": np.zeros((1, 2, 1)),
        "weights_damage": np.full((2, 1, 10), 0.1),
        "weights_gain": np.full((2, 1, 10), 0.1),
        "population": np.ones((2, 1)),
    }
    abatement, damages = moma_half_burden(saved)
    np.testing.assert_allclose(abatement[0, 0], [10.0, 0.0], atol=1e-9)
    np.testing.assert_allclose(damages[0, 0], [0.0, 20.0], atol=1e-9)
