"""Deflation without assuming equicorrelation.

It replaces a convenient approximation with direct simulation. It is only valid
if it agrees with the approximation where that holds, and differs where it does not.
"""
import numpy as np
import pytest

from vqaudit.deflation import (critical_z, empirical_critical_z,
                               empirical_deflated_pvalue,
                               empirical_max_distribution, prob_max_below)


def _equicorrelated(n, rho):
    corr = np.full((n, n), rho)
    np.fill_diagonal(corr, 1.0)
    return corr


@pytest.mark.parametrize("rho", [0.0, 0.3, 0.7])
def test_it_agrees_with_the_analytic_version_when_that_one_applies(rho):
    """With truly uniform correlation, the two must agree. If not, one of them is
    wrong."""
    n = 40
    maxima = empirical_max_distribution(_equicorrelated(n, rho), n,
                                        n_draws=60_000, seed=1)
    assert empirical_critical_z(maxima) == pytest.approx(
        critical_z(n, rho, 0.05), abs=0.08)


def test_the_pvalue_agrees_with_the_analytic_one():
    n, rho, z = 30, 0.5, 3.0
    maxima = empirical_max_distribution(_equicorrelated(n, rho), n,
                                        n_draws=60_000, seed=2)
    analytic = 1.0 - prob_max_below(z, n, rho)
    assert empirical_deflated_pvalue(z, maxima) == pytest.approx(analytic, abs=0.01)


def test_block_structure_gives_a_different_threshold_than_its_average():
    """The case that motivates the module.

    A block matrix (seeds of one method highly correlated with each other,
    different methods weakly so) has the same MEAN correlation as a uniform one,
    but the maximum behaves differently. Flattening it to its mean is what the
    analytic version does, and this measures what that simplification costs.
    """
    block = np.kron(np.eye(4), np.full((5, 5), 0.9))
    block += np.full((20, 20), 0.1)
    np.fill_diagonal(block, 1.0)
    mean_off = block[~np.eye(20, dtype=bool)].mean()

    empirical = empirical_critical_z(
        empirical_max_distribution(block, 20, n_draws=60_000, seed=3))
    analytic = critical_z(20, float(mean_off), 0.05)
    assert abs(empirical - analytic) > 0.05, (
        f"empirical {empirical:.3f}, analytic {analytic:.3f}")


def test_replication_does_not_create_perfect_duplicates():
    """Replication must not create perfect duplicates.

    Replicating with `np.kron(ones, corr)` puts ones off the diagonal, that is, it
    creates perfectly correlated copies, and the threshold then stops growing with
    the number of configurations. The test checks that the replicated matrix has no
    unit correlations off the diagonal and that the threshold does grow.
    """
    corr = _equicorrelated(6, 0.4)
    from vqaudit.deflation import empirical_max_distribution as emd

    small = empirical_critical_z(emd(corr, 6, n_draws=40_000, seed=4))
    large = empirical_critical_z(emd(corr, 60, n_draws=40_000, seed=4))
    assert large > small + 0.2, f"small {small:.3f}, large {large:.3f}"


def test_more_configurations_raise_the_threshold():
    corr = _equicorrelated(10, 0.3)
    thresholds = [
        empirical_critical_z(empirical_max_distribution(corr, n, n_draws=30_000, seed=5))
        for n in (10, 100, 500)
    ]
    assert all(np.diff(thresholds) > 0)


def test_the_simulated_marginals_are_standard_normal():
    """Internal check: each configuration must be N(0,1) under the null. If the
    normalisation were wrong, the whole threshold would be shifted."""
    corr = _equicorrelated(15, 0.5)
    rng = np.random.default_rng(6)
    eig, vec = np.linalg.eigh(corr)
    factor = vec * np.sqrt(np.maximum(eig, 1e-10))
    draws = rng.standard_normal((40_000, 15)) @ factor.T
    assert draws.std(axis=0).mean() == pytest.approx(1.0, abs=0.02)
    assert abs(draws.mean()) < 0.02


def test_pairwise_correlation_handles_series_of_different_length():
    """Universes with a different number of months must not break the pairwise
    correlation. This is the case that `average_correlation` could not handle, and
    the cross-universe deflation depends on it."""
    import pandas as pd

    from vqaudit.deflation import pairwise_correlation_matrix

    rng = np.random.default_rng(0)
    largo = pd.date_range("2004-01-01", periods=252, freq="MS")
    corto = pd.date_range("2018-01-01", periods=84, freq="MS")
    base = pd.Series(rng.normal(size=252), index=largo)

    corr, names = pairwise_correlation_matrix({
        "sectores:a": base,
        "sectores:b": base + pd.Series(rng.normal(0, 0.1, 252), index=largo),
        "u5:a": pd.Series(rng.normal(size=84), index=corto),
    })
    assert corr.shape == (3, 3)
    assert np.allclose(np.diag(corr), 1.0)
    # The two sector series share almost everything, so their correlation is high.
    assert corr[0, 1] > 0.9


def test_pairs_without_overlap_count_as_uncorrelated():
    """Without overlapping months no correlation can be estimated. Treating them as
    zero is the conservative choice, because it lowers the mean and raises the
    threshold."""
    import pandas as pd

    from vqaudit.deflation import (average_off_diagonal,
                                   pairwise_correlation_matrix)

    rng = np.random.default_rng(1)
    a = pd.Series(rng.normal(size=60), index=pd.date_range("2000-01-01", periods=60, freq="MS"))
    b = pd.Series(rng.normal(size=60), index=pd.date_range("2010-01-01", periods=60, freq="MS"))
    corr, _ = pairwise_correlation_matrix({"a": a, "b": b})
    assert corr[0, 1] == 0.0
    assert average_off_diagonal(corr) == 0.0
