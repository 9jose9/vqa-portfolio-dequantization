"""Los competidores clasicos, incluidos los que el articulo auditado no corrio.

El benchmark que falta es el que decide la conclusion. `equal_weight` es el
estandar de esta literatura desde DeMiguel, Garlappi y Uppal (2009), que
mostraron que 1/N bate a la media-varianza fuera de muestra porque esta
sobreajusta el error de estimacion de mu y Sigma. Un trabajo que afirme
diversificacion estructural como ventaja y no lo compare con 1/N no ha medido su
propia afirmacion.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize
from sklearn.covariance import LedoitWolf

TRADING_DAYS = 252


def annual_moments(returns: np.ndarray, shrink: bool = True):
    """Media y covarianza anualizadas.

    `shrink` existe porque los dos brazos del articulo auditado NO usan el mismo
    estimador: el clasico aplica Ledoit-Wolf y el cuantico usa la covarianza
    muestral cruda. Es un confundido, y para medirlo hace falta poder activar y
    desactivar el shrinkage en ambos.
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
    """Markowitz de maximo Sharpe, long-only. El brazo clasico del articulo."""
    mu, cov = annual_moments(returns, shrink)
    n = len(mu)
    return _simplex_solve(
        lambda w: -(w @ mu) / (np.sqrt(w @ cov @ w) + 1e-12), n
    )


def min_variance(returns: np.ndarray, shrink: bool = True, **kw):
    """Minima varianza. No necesita estimar retornos esperados, que es la parte
    imposible, asi que suele batir al maximo Sharpe fuera de muestra."""
    _, cov = annual_moments(returns, shrink)
    return _simplex_solve(lambda w: w @ cov @ w, len(cov))


def risk_parity(returns: np.ndarray, shrink: bool = True, **kw):
    """Paridad de riesgo: cada activo aporta la misma contribucion al riesgo."""
    _, cov = annual_moments(returns, shrink)
    n = len(cov)

    def objective(w):
        port = np.sqrt(w @ cov @ w) + 1e-12
        contrib = w * (cov @ w) / port
        return float(((contrib - port / n) ** 2).sum())

    return _simplex_solve(objective, n)


def inverse_volatility(returns: np.ndarray, **kw):
    """Ponderacion por inversa de la volatilidad. Es la paridad de riesgo
    ingenua, sin correlaciones, y suele quedar sorprendentemente cerca."""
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
