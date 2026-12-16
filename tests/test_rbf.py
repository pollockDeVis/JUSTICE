"""
Tests for the RBF parameter layout (MOMA known issue 2).

RBF.set_decision_vars reads one vector with the centers and radii interleaved, but
the MOMA (and NU) callers pass np.concatenate((centers, radii, weights)). With the
MOMA network (5 RBFs, 3 inputs) the centers then come from levers c0, c2, ..., c14,
r1, r3, ..., r13 and the radii from c1, c3, ..., c13, r0, r2, ..., r14.
RBF.set_parameters uses each lever as named.
"""

import numpy as np

from solvers.emodps.rbf import RBF

N_INPUTS, N_RBFS, N_OUTPUTS = 3, 5, 1  # the MOMA network


def known_parameters():
    n = N_RBFS * N_INPUTS
    centers = np.linspace(-0.9, 0.9, n)          # all distinct, some negative
    radii = np.linspace(0.11, 0.99, n)            # all distinct, in (0, 1]
    weights = np.arange(1.0, N_RBFS * N_OUTPUTS + 1.0)
    return centers, radii, weights


def interleaved(centers, radii, weights):
    """The vector set_decision_vars expects: c0, r0, c1, r1, ..., then the weights."""
    pairs = np.column_stack([centers, radii]).ravel()
    return np.concatenate([pairs, weights])


def test_set_parameters_uses_centers_and_radii_as_named():
    centers, radii, weights = known_parameters()
    rbf = RBF(n_rbfs=N_RBFS, n_inputs=N_INPUTS, n_outputs=N_OUTPUTS)
    rbf.set_parameters(centers, radii, weights)
    np.testing.assert_array_equal(rbf.centers, centers.reshape(N_RBFS, N_INPUTS))
    np.testing.assert_array_equal(rbf.radii, radii.reshape(N_RBFS, N_INPUTS))
    np.testing.assert_allclose(rbf.weights.ravel(), weights / weights.sum())


def test_network_output_uses_the_named_parameters():
    centers, radii, weights = known_parameters()
    rbf = RBF(n_rbfs=N_RBFS, n_inputs=N_INPUTS, n_outputs=N_OUTPUTS)
    rbf.set_parameters(centers, radii, weights)

    x = np.array([[0.2, 0.7], [0.5, 0.1], [0.9, 0.3]])  # inputs x SOWs
    c = centers.reshape(N_RBFS, N_INPUTS)
    r = radii.reshape(N_RBFS, N_INPUTS)
    w = weights / weights.sum()
    expected = np.array([
        sum(w[k] * np.exp(-np.sum((x[:, s] - c[k]) ** 2 / r[k] ** 2)) for k in range(N_RBFS))
        for s in range(x.shape[1])
    ])
    np.testing.assert_allclose(rbf.apply_rbfs(x).ravel(), expected, rtol=1e-12)


def test_set_parameters_equals_set_decision_vars_with_the_interleaved_vector():
    centers, radii, weights = known_parameters()
    named = RBF(n_rbfs=N_RBFS, n_inputs=N_INPUTS, n_outputs=N_OUTPUTS)
    named.set_parameters(centers, radii, weights)
    vector = RBF(n_rbfs=N_RBFS, n_inputs=N_INPUTS, n_outputs=N_OUTPUTS)
    vector.set_decision_vars(interleaved(centers, radii, weights))
    for attribute in ["centers", "radii", "weights"]:
        np.testing.assert_array_equal(getattr(named, attribute), getattr(vector, attribute))


def test_block_vector_in_set_decision_vars_reads_the_wrong_levers():
    """The v1.1.0 behavior that MomaOptions keeps as rbf_parameter_layout "legacy"."""
    centers, radii, weights = known_parameters()
    rbf = RBF(n_rbfs=N_RBFS, n_inputs=N_INPUTS, n_outputs=N_OUTPUTS)
    rbf.set_decision_vars(np.concatenate([centers, radii, weights]))
    np.testing.assert_array_equal(
        rbf.centers.ravel(), np.concatenate([centers[0::2], radii[1::2]])
    )
    np.testing.assert_array_equal(
        rbf.radii.ravel(), np.concatenate([centers[1::2], radii[0::2]])
    )
    # the weights are the last block in both layouts, so they are read correctly
    np.testing.assert_allclose(rbf.weights.ravel(), weights / weights.sum())


def test_set_parameters_does_not_keep_references_to_its_inputs():
    centers, radii, weights = known_parameters()
    rbf = RBF(n_rbfs=N_RBFS, n_inputs=N_INPUTS, n_outputs=N_OUTPUTS)
    rbf.set_parameters(centers, radii, weights)
    centers[:] = 0.0
    radii[:] = 1.0
    assert rbf.centers.min() < 0 and rbf.radii.max() < 1.0
