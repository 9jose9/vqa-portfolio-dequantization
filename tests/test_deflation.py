"""Deflation. A size study decides whether it is useful or decoration."""
import numpy as np
import pytest
from scipy import stats

from vqaudit.deflation import (average_correlation, critical_z, deflated_pvalue,
                               effective_trials, expected_max_independent,
                               prob_max_below)


def test_expected_max_grows_with_the_number_of_trials():
    values = [expected_max_independent(n) for n in (2, 10, 100, 1000)]
    assert all(np.diff(values) > 0)


def test_expected_max_matches_simulation():
    """Check against Monte Carlo, not against another formula."""
    rng = np.random.default_rng(0)
    for n in (5, 50, 500):
        simulated = rng.normal(size=(40_000, n)).max(axis=1).mean()
        assert expected_max_independent(n) == pytest.approx(simulated, abs=0.05)


def test_a_single_trial_needs_no_deflation():
    assert expected_max_independent(1) == 0.0
    assert deflated_pvalue(1.96, 1, 0.0) == pytest.approx(1 - stats.norm.cdf(1.96), abs=1e-9)


def test_correlation_reduces_the_penalty():
    """Configurations that measure almost the same thing are not independent trials.
    Ignoring the correlation would over-deflate."""
    z = 3.0
    independent = deflated_pvalue(z, 200, rho=0.0)
    correlated = deflated_pvalue(z, 200, rho=0.9)
    assert correlated < independent


def test_prob_max_below_matches_simulation_with_correlation():
    rng = np.random.default_rng(1)
    n, rho, z = 40, 0.6, 2.5
    common = rng.normal(size=(60_000, 1))
    idiosyncratic = rng.normal(size=(60_000, n))
    draws = np.sqrt(rho) * common + np.sqrt(1 - rho) * idiosyncratic
    simulated = (draws.max(axis=1) <= z).mean()
    assert prob_max_below(z, n, rho) == pytest.approx(simulated, abs=0.01)


def test_prob_max_below_is_a_distribution_function():
    values = [prob_max_below(z, 50, 0.5) for z in (-2, 0, 2, 4, 6)]
    assert all(np.diff(values) >= -1e-12)
    assert 0.0 <= values[0] and values[-1] <= 1.0 + 1e-12


def test_critical_z_inverts_prob_max_below():
    for n, rho in [(10, 0.0), (100, 0.3), (500, 0.8)]:
        z = critical_z(n, rho, level=0.05)
        assert prob_max_below(z, n, rho) == pytest.approx(0.95, abs=1e-3)


def test_critical_z_rises_with_the_number_of_trials():
    thresholds = [critical_z(n, 0.5) for n in (5, 50, 500)]
    assert all(np.diff(thresholds) > 0)


def test_effective_trials_never_exceeds_the_real_count():
    for n, rho in [(50, 0.0), (50, 0.5), (400, 0.9)]:
        assert 1.0 <= effective_trials(n, rho) <= n + 1e-9


def test_effective_trials_collapses_when_everything_is_correlated():
    """With very high correlation, four hundred configurations carry almost the
    same information as a few, and the honest figure to report is the effective one."""
    assert effective_trials(400, 0.95) < 0.25 * 400


def test_average_correlation_recovers_a_known_value():
    rng = np.random.default_rng(2)
    common = rng.normal(size=(4000, 1))
    series = {f"c{i}": (0.8 * common[:, 0] + 0.6 * rng.normal(size=4000))
              for i in range(6)}
    # corr = 0.8^2 / (0.8^2 + 0.6^2) = 0.64
    assert average_correlation(series) == pytest.approx(0.64, abs=0.05)


def test_average_correlation_is_zero_for_independent_series():
    rng = np.random.default_rng(3)
    series = {f"c{i}": rng.normal(size=3000) for i in range(8)}
    assert average_correlation(series) < 0.05


@pytest.mark.slow
def test_deflation_has_nominal_size_under_the_null():
    """The contrast that justifies the whole module.

    A world with NO effect is simulated: `n` correlated configurations, none
    better than the benchmark. The rate at which deflation declares the best one
    significant must be around the nominal level. Without this check, the correction
    would be a formula without a guarantee.
    """
    rng = np.random.default_rng(11)
    n_trials, rho, level = 60, 0.7, 0.05
    threshold = critical_z(n_trials, rho, level)

    rejections = 0
    repetitions = 3000
    for _ in range(repetitions):
        common = rng.normal()
        draws = np.sqrt(rho) * common + np.sqrt(1 - rho) * rng.normal(size=n_trials)
        if draws.max() > threshold:
            rejections += 1
    rate = rejections / repetitions
    assert 0.03 < rate < 0.07, f"rejection rate {rate:.4f}"
