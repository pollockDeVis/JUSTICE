"""
Fix 6 (preparation): the analysis that sets the MOMA epsilons from a pilot run.
The pilot itself runs on the cluster; these tests use synthetic fronts.
"""

import sys

import numpy as np
import pandas as pd

import moma_sites

sys.path.insert(0, str(moma_sites.REPO_ROOT / "analysis"))
import pilot_epsilons as pe  # noqa: E402

PILOT_EPSILONS = [1e-4] * 5 + [0.01]


def _front(n=40, width=0.05, seed=0):
    """A trade-off front: more welfare in every region comes with a higher
    fraction above 2 C (in steps of 0.02, as with 50 SOWs)."""
    rng = np.random.default_rng(seed)
    t = np.sort(rng.uniform(0, 1, n))
    welfare = -100.0 + width * t[:, None] + rng.normal(0, width / 50, (n, 5))
    fraction = np.round((0.2 + 0.6 * t) / 0.02) * 0.02
    return pd.DataFrame(np.column_stack([welfare, fraction]), columns=pe.OBJECTIVES)


def test_a_front_optimized_in_the_declared_directions_passes():
    front = _front()
    values = front.to_numpy()
    kept = values[pe.nondominated(values, PILOT_EPSILONS)]
    assert pe.direction_check(kept, PILOT_EPSILONS) == "ok"


def test_an_archive_optimized_with_welfare_minimized_is_flagged():
    """Known issue 7: lower welfare with a lower fraction is what Borg returned."""
    values = _front().to_numpy()
    values[:, :5] = -values[:, :5] - 200.0  # welfare now falls as the fraction falls
    kept = values[pe.nondominated(values, PILOT_EPSILONS, maximize=[])]
    assert pe.direction_check(kept, PILOT_EPSILONS) == "minimized"


def test_proposed_welfare_epsilons_are_one_percent_of_the_range():
    values = _front(width=0.05).to_numpy()
    proposed = pe.propose_epsilons(values)
    ranges = values[:, :5].max(axis=0) - values[:, :5].min(axis=0)
    np.testing.assert_allclose(proposed[:5], 0.01 * ranges)
    assert proposed[5] == 0.01


def _island_archive(seed):
    """An island's final archive: epsilon-nondominated, as Borg returns it."""
    front = _front(seed=seed)
    return front.iloc[pe.nondominated(front.to_numpy(), PILOT_EPSILONS)]


def test_a_wide_front_has_a_coarse_filter_with_five_candidates():
    result = pe.analyse([_island_archive(1), _island_archive(2)], PILOT_EPSILONS)
    assert result["direction_checks"] == ["ok", "ok"]
    assert result["coarse_filters"]
    assert all(len(f["rows"]) == pe.N_CANDIDATES for f in result["coarse_filters"])


def test_a_front_too_narrow_for_five_candidates_is_reported():
    narrow = _front(n=4)
    assert pe.coarse_filters(narrow.to_numpy()) == []
