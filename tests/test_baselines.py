"""The classical competitors. Without these the study measures nothing."""
import numpy as np
import pytest

from vqaudit.baselines import (
    BASELINES,
    annual_moments,
    equal_weight,
    inverse_volatility,
    max_sharpe,
    min_variance,
    risk_parity,
)


def _returns(n_obs=750, n_assets=6, seed=0):
    rng = np.random.default_rng(seed)
    factor = rng.normal(scale=0.01, size=(n_obs, 1))
    return 0.6 * factor + rng.normal(scale=0.008, size=(n_obs, n_assets))


@pytest.mark.parametrize("name", sorted(BASELINES))
def test_every_baseline_returns_a_valid_portfolio(name):
    w, _ = BASELINES[name](_returns())
    assert w.sum() == pytest.approx(1.0)
    assert (w >= -1e-12).all()


def test_min_variance_beats_the_others_in_sample_variance():
    """Solver sanity check: if minimum variance does not achieve the lowest
    in-sample variance, the optimiser is wrong."""
    r = _returns()
    _, cov = annual_moments(r)
    def var(w):
        return w @ cov @ w
    w_min, _ = min_variance(r)
    for other in (equal_weight, max_sharpe, risk_parity, inverse_volatility):
        w, _ = other(r)
        assert var(w_min) <= var(w) + 1e-10


def test_max_sharpe_beats_the_others_in_sample_sharpe():
    r = _returns()
    mu, cov = annual_moments(r)
    def sharpe(w):
        return (w @ mu) / np.sqrt(w @ cov @ w)
    w_best, _ = max_sharpe(r)
    for other in (equal_weight, min_variance, risk_parity):
        w, _ = other(r)
        assert sharpe(w_best) >= sharpe(w) - 1e-8


def test_risk_parity_equalises_risk_contributions():
    r = _returns()
    _, cov = annual_moments(r)
    w, _ = risk_parity(r)
    port = np.sqrt(w @ cov @ w)
    contrib = w * (cov @ w) / port
    assert contrib.std() / contrib.mean() < 0.05


def test_shrinkage_changes_the_covariance():
    """The two arms of the audited study do NOT share an estimator: the classical
    one applies Ledoit-Wolf and the quantum one uses the raw sample covariance. To
    measure that confounder the difference has to be real."""
    r = _returns(n_obs=120, n_assets=10, seed=3)
    _, shrunk = annual_moments(r, shrink=True)
    _, raw = annual_moments(r, shrink=False)
    assert not np.allclose(shrunk, raw)
    off = ~np.eye(10, dtype=bool)
    assert np.abs(shrunk[off]).mean() < np.abs(raw[off]).mean()


def test_equal_weight_needs_no_estimation():
    """1/N does not look at the data, and therefore cannot overfit it. This is the
    reason why DeMiguel, Garlappi and Uppal (2009) use it as a benchmark."""
    a, _ = equal_weight(_returns(seed=1))
    b, _ = equal_weight(_returns(seed=2))
    np.testing.assert_allclose(a, b)
