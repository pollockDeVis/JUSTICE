"""
Tests for the objective directions in the Borg adapter.

The Borg C library minimizes every objective. The adapter must negate the objectives
declared as maximized before Borg sees them, and negate them back in everything it
returns or writes (results and runtime CSVs). Before this fix, the MOMADPS runs passed
regional welfare to Borg unchanged, so Borg minimized it (known issue 7).

These tests do not need the Borg library. `tests/borg_direction_smoke.py` checks the
same behavior end to end with a compiled Borg library.

Run with pytest from the repository root.
"""

import csv
import os

from platypus import Problem, Real

from solvers.moea.borg_platypus_adapter import (
    BorgMOEA,
    _create_intermediate_archives,
    _process_runtime_file,
    objective_signs_from_outcomes,
    objective_signs_from_problem,
    set_ema_context,
)

MAXIMIZE, MINIMIZE, INFO = 1, -1, 0


class _Outcome:
    """Stand-in for an EMA ScalarOutcome (kind: 1 maximize, -1 minimize, 0 info)."""

    def __init__(self, name, kind):
        self.name = name
        self.kind = kind


class _Lever:
    def __init__(self, name):
        self.name = name


class _Model:
    def __init__(self, levers, outcomes, constants=()):
        self.levers = levers
        self.outcomes = outcomes
        self.constants = list(constants)


def _problem(directions):
    problem = Problem(2, len(directions))
    problem.types[:] = Real(0.0, 1.0)
    for i, d in enumerate(directions):
        problem.directions[i] = d
    problem.function = lambda x: [x[0], x[1]][: len(directions)]
    return problem


def _clear_context():
    set_ema_context(model=None, evaluation=None)


def test_signs_from_ema_outcomes():
    outcomes = [
        _Outcome("welfare_a", MAXIMIZE),
        _Outcome("welfare_b", MAXIMIZE),
        _Outcome("note", INFO),
        _Outcome("fraction", MINIMIZE),
    ]
    assert objective_signs_from_outcomes(outcomes) == [-1.0, -1.0, 1.0]


def test_signs_from_platypus_directions():
    problem = _problem([Problem.MAXIMIZE, Problem.MINIMIZE])
    assert objective_signs_from_problem(problem) == [-1.0, 1.0]


def test_callback_negates_maximized_objectives_problem_mode():
    _clear_context()
    problem = _problem([Problem.MAXIMIZE, Problem.MINIMIZE])
    algorithm = BorgMOEA(problem, epsilons=[0.01, 0.01], direct_evaluation=False)
    callback = algorithm._make_callback()
    assert callback(0.3, 0.6) == [-0.3, 0.6]
    assert algorithm._to_natural([-0.3, 0.6]) == [0.3, 0.6]


def test_callback_negates_maximized_objectives_direct_mode():
    model = _Model(
        levers=[_Lever("x0"), _Lever("x1")],
        outcomes=[_Outcome("welfare", MAXIMIZE), _Outcome("fraction", MINIMIZE)],
    )

    def evaluation(**kwargs):
        return (kwargs["x0"] * 10.0, kwargs["x1"])

    set_ema_context(model=model, evaluation=evaluation)
    try:
        problem = _problem([Problem.MAXIMIZE, Problem.MINIMIZE])
        algorithm = BorgMOEA(problem, epsilons=[0.01, 0.01], direct_evaluation=True)
        callback = algorithm._make_callback()
        assert callback(0.25, 0.5) == [-2.5, 0.5]
    finally:
        _clear_context()


def test_minimize_only_problem_is_unchanged():
    """The NU optimization declares both objectives as minimized; nothing may change."""
    _clear_context()
    problem = _problem([Problem.MINIMIZE, Problem.MINIMIZE])
    algorithm = BorgMOEA(problem, epsilons=[0.01, 0.01], direct_evaluation=False)
    callback = algorithm._make_callback()
    assert callback(0.3, 0.6) == [0.3, 0.6]


def _write_runtime(path, rows_by_nfe):
    with open(path, "w") as fh:
        for nfe, rows in rows_by_nfe:
            fh.write(f"//NFE={nfe}\n")
            for row in rows:
                fh.write(" ".join(str(v) for v in row) + "\n")
            fh.write("#\n")


def _read_csv(path):
    with open(path) as fh:
        return list(csv.reader(fh))


def test_runtime_csv_restores_natural_objectives(tmp_path):
    header = ["x0", "x1", "welfare", "fraction"]
    runtime = tmp_path / "mm_0.runtime"
    # Borg writes the values it saw: welfare negated, fraction as is
    _write_runtime(runtime, [(100, [[0.1, 0.2, -1650.5, 0.42]])])
    _process_runtime_file(str(runtime), header, str(tmp_path / "mm_0"), [-1.0, 1.0])
    rows = _read_csv(tmp_path / "mm_0" / "100.csv")
    assert rows[0] == header
    assert [float(v) for v in rows[1]] == [0.1, 0.2, 1650.5, 0.42]


def test_runtime_csv_unchanged_without_signs(tmp_path):
    header = ["x0", "welfare"]
    runtime = tmp_path / "mm_0.runtime"
    _write_runtime(runtime, [(100, [[0.1, 5.0]])])
    _process_runtime_file(str(runtime), header, str(tmp_path / "mm_0"))
    rows = _read_csv(tmp_path / "mm_0" / "100.csv")
    assert [float(v) for v in rows[1]] == [0.1, 5.0]


def test_intermediate_archives_pass_signs_to_every_island(tmp_path):
    header = ["x0", "welfare", "fraction"]
    for island in range(2):
        _write_runtime(
            tmp_path / f"mm_{island}.runtime", [(200, [[0.5, -100.0 - island, 0.3]])]
        )
    _create_intermediate_archives(
        str(tmp_path), None, 2, header, objective_signs=[-1.0, 1.0]
    )
    for island in range(2):
        rows = _read_csv(tmp_path / "mm_intermediate" / f"mm_{island}" / "200.csv")
        assert float(rows[1][1]) == 100.0 + island
    assert os.path.isfile(tmp_path / "mm_intermediate.zip")
