"""Tests for removing Pareto-Nash equilibria that another equilibrium dominates."""

import pandas as pd

from justice.util.pareto_nash_search import undominated_equilibria


def make_profiles(rows):
    """rows: list of (welfare_0, welfare_1, fraction_above_threshold)."""
    return pd.DataFrame(
        rows, columns=["welfare_0", "welfare_1", "fraction_above_threshold"]
    ).assign(a0=0, a1=0)


def test_equilibrium_worse_for_everyone_is_removed():
    # Profile 1 has higher welfare for both agents and the same temperature outcome.
    pn = make_profiles([(1.0, 1.0, 0.5), (2.0, 2.0, 0.5)])
    assert undominated_equilibria(pn).tolist() == [False, True]


def test_lower_fraction_counts_as_better():
    pn = make_profiles([(1.0, 1.0, 0.6), (1.0, 1.0, 0.4)])
    assert undominated_equilibria(pn).tolist() == [False, True]


def test_trade_offs_are_both_kept():
    # Agent 0 prefers profile 0, agent 1 prefers profile 1: neither dominates.
    pn = make_profiles([(2.0, 1.0, 0.5), (1.0, 2.0, 0.5)])
    assert undominated_equilibria(pn).tolist() == [True, True]


def test_identical_payoffs_do_not_dominate_each_other():
    pn = make_profiles([(1.0, 1.0, 0.5), (1.0, 1.0, 0.5)])
    assert undominated_equilibria(pn).tolist() == [True, True]


def test_result_keeps_the_input_index():
    pn = make_profiles([(1.0, 1.0, 0.5), (2.0, 2.0, 0.5)])
    pn.index = [10, 98]
    flags = undominated_equilibria(pn)
    assert flags.index.tolist() == [10, 98]
    assert flags.name == "is_undominated_equilibrium"
