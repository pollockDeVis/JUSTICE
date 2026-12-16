"""
The Normative Uncertainty (NU) paper reproduces with JUSTICE v1.1.0. This test runs
archived NU policies through both NU code paths and checks that every output is
bit-identical to the golden outputs recorded with v1.1.0 (see nu_cases.py and
record_nu_golden.py).

Every behavior change on the fixes branch must be opt-in, with the v1.1.0 behavior
as the default; this test fails as soon as a default changes.

The last bits depend on the platform, so the digests are recorded per environment.
In an environment without recorded digests, the test compares the objectives and
the diagnostic arrays with the reference environment, within the tolerances in
nu_cases.py, and warns that the comparison was not exact.

The re-evaluation case runs all 1001 climate members and needs about 6 GB of memory.
"""

import json
import warnings

import numpy as np
import pytest

import nu_cases

GOLDEN = json.loads(nu_cases.GOLDEN_JSON.read_text())
REPO_ROOT = nu_cases.GOLDEN_DIR.parents[2]
ENVIRONMENT = nu_cases.environment_key()
RECORDED = GOLDEN["environments"].get(ENVIRONMENT, {}).get("cases", {})
REFERENCE = GOLDEN["environments"][GOLDEN["reference_environment"]]["cases"]

# 7b7ba25 (Nov 19, 2026) changed the default growth limit of EmissionControlConstraint,
# which the NU paths use. The next commit makes it opt-in and removes this marker.
_GROWTH_CAP_DEFAULT_CHANGED = pytest.mark.xfail(
    strict=True, reason="7b7ba25 changed the EmissionControlConstraint default"
)


@pytest.fixture(scope="module")
def golden_arrays():
    with np.load(nu_cases.GOLDEN_NPZ) as data:
        return {name: data[name] for name in data.files}


@pytest.fixture(scope="module")
def policies():
    return nu_cases.load_policies()


def _diagnostic_differences(case, summary, golden_arrays):
    lines = []
    for name, values in summary["diagnostics"].items():
        diff = np.abs(np.asarray(values) - golden_arrays[f"{case}/{name}"])
        if diff.max() > 0:
            first = tuple(int(i) for i in np.argwhere(diff > 0)[0])
            lines.append(f"  {name}: max abs diff {diff.max():.3e}, first at index {first}")
    return lines


def _compare_exact(case, summary, golden_arrays):
    expected = RECORDED[case]["digests"]
    changed = sorted(n for n in expected if summary["digests"].get(n) != expected[n])
    missing = sorted(set(expected) - set(summary["digests"]))
    added = sorted(set(summary["digests"]) - set(expected))
    if not (changed or missing or added):
        return
    lines = [f"{case}: outputs differ from v1.1.0 in {ENVIRONMENT}."]
    if changed:
        lines.append(f"  changed arrays: {changed}")
    if missing or added:
        lines.append(f"  missing: {missing}; new: {added}")
    lines.append(f"  compared with the diagnostics of {GOLDEN['reference_environment']}:")
    lines += _diagnostic_differences(case, summary, golden_arrays)
    if summary["objectives"] is not None:
        lines.append(f"  objectives {list(summary['objectives'])}, "
                     f"v1.1.0 {RECORDED[case]['objectives']}")
    pytest.fail("\n".join(lines))


def _compare_within_tolerance(case, summary, golden_arrays):
    warnings.warn(
        f"No v1.1.0 digests for {case} in {ENVIRONMENT}: compared with "
        f"{GOLDEN['reference_environment']} within tolerance, not exactly. "
        "Record this environment with record_nu_golden.py for an exact check.",
        stacklevel=2,
    )
    problems = []
    if summary["objectives"] is not None:
        expected = np.asarray(REFERENCE[case]["objectives"])
        if not np.allclose(summary["objectives"], expected, rtol=nu_cases.OBJECTIVES_RTOL, atol=0):
            problems.append(f"  objectives {list(summary['objectives'])}, v1.1.0 {list(expected)}")
    for name, values in summary["diagnostics"].items():
        reference = golden_arrays[f"{case}/{name}"]
        if not np.allclose(values, reference, rtol=0, atol=nu_cases.DIAGNOSTICS_ATOL):
            diff = np.abs(np.asarray(values) - reference)
            problems.append(f"  {name}: max abs diff {diff.max():.3e}")
    if problems:
        pytest.fail(f"{case}: outputs differ from v1.1.0 beyond the platform tolerance.\n"
                    + "\n".join(problems))


def _compare(case, summary, golden_arrays):
    if case in RECORDED:
        _compare_exact(case, summary, golden_arrays)
    else:
        _compare_within_tolerance(case, summary, golden_arrays)


def test_golden_outputs_come_from_v110():
    assert GOLDEN["commit"] == nu_cases.V110_COMMIT
    assert all(e["source"].endswith("v1.1.0") or "v1.1.0" in e["source"]
               for e in GOLDEN["environments"].values())


@_GROWTH_CAP_DEFAULT_CHANGED
def test_optimization_objective_matches_v110(policies, golden_arrays):
    """model_wrapper_emodps: objectives and all outputs for the SSP2 policies."""
    results = nu_cases.run_emodps_cases(REPO_ROOT, policies)
    assert sorted(results) == sorted(c for c in REFERENCE if c.startswith("emodps/"))
    for case, summary in results.items():
        _compare(case, summary, golden_arrays)


@_GROWTH_CAP_DEFAULT_CHANGED
def test_reevaluation_matches_v110(golden_arrays):
    """run_model_with_optimal_policy: all outputs with all 1001 climate members."""
    results = nu_cases.run_reevaluation_case()
    for case, summary in results.items():
        _compare(case, summary, golden_arrays)
