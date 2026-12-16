"""
Fix 8: hypervolume with maximized objectives (MOMA known issue 5).

calculate_hypervolume_from_archives scaled the objectives and passed them to DEAP,
which assumes minimization, without flipping the maximized ones. For MOMA the five
welfare objectives were therefore treated as minimized: raising every welfare by
0.5 lowered the hypervolume. Maximized objectives are now 1 - their scaled value,
and the normalization box can be set explicitly. All-minimized problems (NU) are
unchanged.
"""

import tarfile

import numpy as np
import pandas as pd
import pytest
from deap.tools import _hypervolume
from sklearn.preprocessing import MinMaxScaler

from solvers.convergence.hypervolume import (
    calculate_hypervolume_from_archives,
    objective_bounds_from_archives,
)

OBJECTIVES = ["welfare_a", "welfare_b", "fraction"]
MOMA_DIRECTIONS = ["max", "max", "min"]


def _front(rng, n=25):
    """Points on a trade-off: more welfare comes with a higher fraction."""
    t = np.sort(rng.uniform(0.0, 1.0, n))
    return pd.DataFrame({
        "welfare_a": -110 + 2.0 * t + rng.normal(0, 0.05, n),
        "welfare_b": -100 + 1.5 * t + rng.normal(0, 0.05, n),
        "fraction": 0.2 + 0.6 * t,
    })


def _write_archive(path, checkpoints):
    """An archive file as EMA's ArchiveLogger writes it: <folder>/<nfe>.csv."""
    folder = path.parent / "archive_tmp"
    folder.mkdir(exist_ok=True)
    for nfe, frame in checkpoints.items():
        frame.assign(x0=0.5)[["x0", *OBJECTIVES]].to_csv(folder / f"{nfe}.csv", index=False)
    with tarfile.open(path, "w:gz") as tar:
        tar.add(folder, arcname="archive_tmp")
    return path


def _hypervolumes(tmp_path, checkpoints, directions, bounds=None, reference=None):
    archive = _write_archive(tmp_path / "run.tar.gz", checkpoints)
    if reference is None:
        reference = checkpoints[min(checkpoints)]
    reference.to_csv(tmp_path / "reference_set.csv", index=False)
    if bounds == "archives":
        bounds = objective_bounds_from_archives(
            OBJECTIVES, tmp_path, ["run.tar.gz"], extra_frames=(reference,)
        )
    scores = calculate_hypervolume_from_archives(
        list_of_objectives=OBJECTIVES,
        direction_of_optimization=directions,
        input_data_path=str(tmp_path),
        file_name=archive.name,
        saving=False,
        global_reference_set=True,
        global_reference_set_path=str(tmp_path),
        global_reference_set_file="reference_set.csv",
        normalization_bounds=bounds,
    )
    return dict(zip(scores["nfe"], scores["hypervolume"]))


@pytest.mark.parametrize("bounds", [None, "archives"], ids=["reference-set scaling", "explicit bounds"])
def test_raising_every_welfare_does_not_lower_the_hypervolume(tmp_path, bounds):
    """The evidence of known issue 5: welfare + 0.5 in every region."""
    front = _front(np.random.default_rng(0))
    better = front.assign(welfare_a=front.welfare_a + 0.5, welfare_b=front.welfare_b + 0.5)
    hv = _hypervolumes(tmp_path, {100: front, 200: better}, MOMA_DIRECTIONS, bounds)
    assert hv[200] > hv[100]


def test_treating_welfare_as_minimized_lowers_it(tmp_path):
    """What the code did before fix 8 (no directions applied)."""
    front = _front(np.random.default_rng(0))
    better = front.assign(welfare_a=front.welfare_a + 0.5, welfare_b=front.welfare_b + 0.5)
    hv = _hypervolumes(tmp_path, {100: front, 200: better}, ["min", "min", "min"])
    assert hv[200] < hv[100]


@pytest.mark.parametrize("bounds", [None, "archives"], ids=["reference-set scaling", "explicit bounds"])
def test_improving_one_solution_never_lowers_the_hypervolume(tmp_path, bounds):
    rng = np.random.default_rng(1)
    front = _front(rng)
    checkpoints = {100: front}
    for k in range(1, 31):
        changed = front.copy()
        row = int(rng.integers(len(front)))
        column = OBJECTIVES[int(rng.integers(len(OBJECTIVES)))]
        step = float(rng.uniform(0.01, 0.3))
        changed.loc[row, column] += step if column != "fraction" else -step / 10
        checkpoints[100 + k] = changed
    hv = _hypervolumes(tmp_path, checkpoints, MOMA_DIRECTIONS, bounds)
    assert all(hv[nfe] >= hv[100] - 1e-15 for nfe in hv)


def test_all_minimized_problems_are_unchanged(tmp_path):
    """NU declares both objectives minimized: the result is the v1.1.0 computation."""
    rng = np.random.default_rng(2)
    reference = _front(rng)
    later = _front(rng)
    hv = _hypervolumes(tmp_path, {100: later}, ["min", "min", "min"], reference=reference)

    scaler = MinMaxScaler().fit(reference[OBJECTIVES].values)
    maxima = scaler.transform(reference[OBJECTIVES].values).max(axis=0)
    expected = _hypervolume.hv.hypervolume(scaler.transform(later[OBJECTIVES].values), maxima)
    assert hv[100] == expected


def test_explicit_bounds_cover_every_checkpoint_and_the_reference_set(tmp_path):
    rng = np.random.default_rng(3)
    first, second, reference = _front(rng), _front(rng) + 5.0, _front(rng) - 5.0
    _write_archive(tmp_path / "run.tar.gz", {100: first, 200: second})
    lower, upper = objective_bounds_from_archives(
        OBJECTIVES, tmp_path, ["run.tar.gz"], extra_frames=(reference,)
    )
    everything = pd.concat([first, second, reference])[OBJECTIVES]
    # rtol: the archives are read back from CSV, which may change the last bit
    np.testing.assert_allclose(lower, everything.min().values, rtol=1e-14)
    np.testing.assert_allclose(upper, everything.max().values, rtol=1e-14)


def test_with_explicit_bounds_a_solution_at_the_ideal_corner_fills_the_box(tmp_path):
    lower, upper = np.array([-120.0, -110.0, 0.0]), np.array([-100.0, -90.0, 1.0])
    ideal = pd.DataFrame([{"welfare_a": -100.0, "welfare_b": -90.0, "fraction": 0.0}])
    hv = _hypervolumes(tmp_path, {100: ideal}, MOMA_DIRECTIONS, bounds=(lower, upper))
    assert hv[100] == pytest.approx(1.0)


def test_inconsistent_directions_and_bounds_are_refused(tmp_path):
    front = _front(np.random.default_rng(4))
    with pytest.raises(ValueError, match="directions"):
        _hypervolumes(tmp_path, {100: front}, ["max", "min"])
    with pytest.raises(ValueError, match="Unknown directions"):
        _hypervolumes(tmp_path, {100: front}, ["max", "max", "minimize"])
    with pytest.raises(ValueError, match="upper bound"):
        _hypervolumes(tmp_path, {100: front}, MOMA_DIRECTIONS,
                      bounds=(np.zeros(3), np.array([1.0, 0.0, 1.0])))
