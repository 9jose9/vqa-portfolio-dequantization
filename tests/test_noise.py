"""The effect of noise, checked against the density-matrix simulator."""
import numpy as np
import pytest

from vqaudit.ansatz import paper_closed_form
from vqaudit.noise import (contracted_closed_form, depolarising_contraction,
                           noisy_readout)
from vqaudit.weights import equal_weight_fraction, expvals_to_weights


def test_zero_noise_leaves_the_expectation_untouched():
    assert depolarising_contraction(0.0) == 1.0
    theta = np.random.default_rng(0).normal(size=6)
    np.testing.assert_allclose(contracted_closed_form(theta, 0.0),
                               paper_closed_form(theta), atol=1e-14)


def test_maximal_noise_destroys_the_expectation():
    """With p = 3/4 the depolarising channel is completely destructive."""
    assert depolarising_contraction(0.75) == pytest.approx(0.0, abs=1e-12)


def test_the_contraction_is_multiplicative_in_the_number_of_channels():
    assert depolarising_contraction(0.05, 3) == pytest.approx(
        depolarising_contraction(0.05) ** 3)


@pytest.mark.parametrize("p", [0.0, 0.02, 0.1])
def test_the_closed_form_matches_the_density_matrix_simulator(p):
    """The analytical prediction against the real simulator. If they do not agree,
    the explanation of the effect of noise is wrong."""
    n = 5
    readout = noisy_readout(n, 1, p, "chain")
    for seed in range(3):
        theta = np.random.default_rng(seed).normal(size=n)
        np.testing.assert_allclose(readout(theta),
                                   contracted_closed_form(theta, p), atol=1e-10)


def test_noise_pushes_the_portfolio_towards_equal_weight():
    """The main claim of the module: noise does not randomise, it leads to 1/N.

    The SAME draws of theta for all noise levels. With different draws per level,
    Monte Carlo noise breaks the monotonicity in the ranges where the effect is
    small, and what would be measured is the sampling rather than the noise of the
    circuit.
    """
    rng = np.random.default_rng(3)
    draws = rng.normal(size=(400, 12))

    levels = (0.0, 0.01, 0.05, 0.15, 0.4, 0.7)
    fractions = []
    for p in levels:
        values = [
            equal_weight_fraction(expvals_to_weights(contracted_closed_form(theta, p)))
            for theta in draws
        ]
        fractions.append(float(np.mean(values)))

    assert np.all(np.diff(fractions) > 0), f"should increase: {fractions}"
    # The CONVERGENCE is tested, not an invented level: the distance remaining
    # to 1/N must shrink to a small fraction of the initial one.
    remaining = [1.0 - f for f in fractions]
    assert remaining[-1] < 0.15 * remaining[0], (
        f"remaining {remaining[-1]:.4f} of {remaining[0]:.4f}")


def test_the_contraction_grows_along_the_chain():
    """Assets at the end pick up more noise factors, so noise accentuates the bias
    the map already had instead of spreading it out."""
    theta = np.zeros(8)          # cosines at one: isolates the effect of noise
    values = np.abs(contracted_closed_form(theta, 0.05))
    assert np.all(np.diff(values) < 0)


def test_a_noiseless_and_a_noisy_portfolio_differ():
    """Control: if noise changed nothing, there would be nothing to report."""
    theta = np.random.default_rng(7).normal(size=10)
    clean = expvals_to_weights(contracted_closed_form(theta, 0.0))
    noisy = expvals_to_weights(contracted_closed_form(theta, 0.05))
    assert np.abs(clean - noisy).sum() > 0.05
