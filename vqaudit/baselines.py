"""The classical competitors, including those the audited study did not run.

The missing benchmark is the one that decides the conclusion. `equal_weight` is
the standard of this literature since DeMiguel, Garlappi and Uppal (2009), who
showed that 1/N beats mean-variance out of sample because the latter overfits
the estimation error in mu and Sigma. A paper that claims structural
diversification as an advantage and does not compare it with 1/N has not
measured its own claim.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize
from sklearn.covariance import LedoitWolf

TRADING_DAYS = 252


def annual_moments(returns: np.ndarray, shrink: bool = True):
    """Annualised mean and covariance.

    `shrink` exists because the two arms of the audited study do NOT use the same
    estimator: the classical one applies Ledoit-Wolf and the quantum one uses the
    raw sample covariance. This is a confounder, and measuring it requires being
    able to switch shrinkage on and off in both.
    """
    r = np.asarray(returns, dtype=float)
    mu = r.mean(axis=0) * TRADING_DAYS
    if shrink:
        cov = LedoitWolf().fit(r).covariance_ * TRADING_DAYS
    else:
        cov = np.cov(r, rowvar=False) * TRADING_DAYS
    return mu, np.atleast_2d(cov)


def _simplex_solve(objective, n, x0=None):
    res = minimize(
        objective,
        np.ones(n) / n if x0 is None else x0,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * n,
        constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1.0}],
        options={"maxiter": 1000, "ftol": 1e-12},
    )
    if not res.success or not np.isfinite(res.x).all():
        return np.ones(n) / n, True
    w = np.clip(res.x, 0.0, None)
    total = w.sum()
    if total <= 0:
        return np.ones(n) / n, True
    return w / total, False


def equal_weight(returns: np.ndarray, **kw):
    n = np.asarray(returns).shape[1]
    return np.ones(n) / n, False


def max_sharpe(returns: np.ndarray, shrink: bool = True, **kw):
    """Markowitz maximum Sharpe, long-only. The classical arm of the paper."""
    mu, cov = annual_moments(returns, shrink)
    n = len(mu)
    return _simplex_solve(
        lambda w: -(w @ mu) / (np.sqrt(w @ cov @ w) + 1e-12), n
    )


def min_variance(returns: np.ndarray, shrink: bool = True, **kw):
    """Minimum variance. It does not need to estimate expected returns, which is
    the impossible part, so it tends to beat maximum Sharpe out of sample."""
    _, cov = annual_moments(returns, shrink)
    return _simplex_solve(lambda w: w @ cov @ w, len(cov))


def risk_parity(returns: np.ndarray, shrink: bool = True, **kw):
    """Risk parity: each asset contributes the same share of risk."""
    _, cov = annual_moments(returns, shrink)
    n = len(cov)

    def objective(w):
        port = np.sqrt(w @ cov @ w) + 1e-12
        contrib = w * (cov @ w) / port
        return float(((contrib - port / n) ** 2).sum())

    return _simplex_solve(objective, n)


def inverse_volatility(returns: np.ndarray, **kw):
    """Inverse-volatility weighting. It is naive risk parity, ignoring
    correlations, and tends to land surprisingly close."""
    sd = np.asarray(returns, dtype=float).std(axis=0)
    inv = 1.0 / np.maximum(sd, 1e-12)
    return inv / inv.sum(), False


BASELINES = {
    "equal_weight": equal_weight,
    "max_sharpe": max_sharpe,
    "min_variance": min_variance,
    "risk_parity": risk_parity,
    "inverse_vol": inverse_volatility,
}
