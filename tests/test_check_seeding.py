"""
analysis/check_seeding.py, the seeding check of fix 5, on evaluation logs written
here: the comparison of the first decision vectors per island across three runs.
The check itself on MM-Borg runs is part of analysis/hpc/mpi_test.sh (SEEDING=1).
"""

import numpy as np

from analysis import check_seeding as cs


def _write_run(folder, islands, first_seed=0, shuffle=1):
    """Evaluation logs as run_optimization --log-evaluations writes them: per rank,
    lines "start x1 x2 ...", the vectors of each island split over two workers."""
    logs = folder / "evaluations"
    logs.mkdir(parents=True)
    for island, seed in enumerate(islands):
        vectors = np.random.default_rng(seed).random((30, 4))
        order = np.random.default_rng(shuffle + island).permutation(30)
        starts = np.linspace(0.0, 29.0, 30)
        for rank in (2 * island + 1, 2 * island + 2):
            rows = order[rank % 2::2]
            lines = [" ".join([f"{starts[i]:.3f}", *map(repr, vectors[i])]) for i in rows]
            (logs / f"island_{island}_rank_{rank}.txt").write_text("\n".join(lines) + "\n")
    return folder


def test_the_seeding_works_when_a_equals_b_and_differs_from_c(tmp_path, capsys):
    a = _write_run(tmp_path / "a" / "01_pilot", [42, 43])
    b = _write_run(tmp_path / "b" / "01_pilot", [42, 43], shuffle=7)
    c = _write_run(tmp_path / "c" / "01_pilot", [44, 45])
    code = cs.main([str(a.parent), str(b.parent), str(c.parent), "--first", "20"])
    assert code == 0
    assert "the seeding works" in capsys.readouterr().out


def test_a_different_b_means_the_seed_has_no_effect(tmp_path):
    a = cs.initial_vectors(_write_run(tmp_path / "a", [42, 43]), 20)
    b = cs.initial_vectors(_write_run(tmp_path / "b", [50, 51]), 20)
    c = cs.initial_vectors(_write_run(tmp_path / "c", [44, 45]), 20)
    result = cs.compare(a, b, c)
    assert not result["A_equals_B"]
    assert result["verdict"].startswith("A != B")


def test_islands_with_the_same_population_are_found(tmp_path):
    """As without a seed: every island starts from the default Mersenne Twister."""
    a = cs.initial_vectors(_write_run(tmp_path / "a", [5, 5]), 20)
    b = cs.initial_vectors(_write_run(tmp_path / "b", [5, 5]), 20)
    c = cs.initial_vectors(_write_run(tmp_path / "c", [5, 5]), 20)
    result = cs.compare(a, b, c)
    assert result["identical_island_pairs_in_A"] == [[0, 1]]
    assert result["verdict"].startswith("A = C")


def test_only_the_first_vectors_by_start_time_count(tmp_path):
    folder = _write_run(tmp_path / "a", [42])
    first = cs.initial_vectors(folder, 10)[0]
    vectors = np.random.default_rng(42).random((30, 4))
    assert first == {tuple(map(repr, v)) for v in vectors[:10]}
