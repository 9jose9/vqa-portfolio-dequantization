"""Portfolios that deviate from 1/N without looking at the data.

It is the control that decides how to interpret the VQA's advantage over the
equal-weight portfolio.

The universe of the audited study was chosen in 2025 and is backtested from
2016, so it includes survivors: NVDA, AAPL and MSFT among them. In such a
universe, **any** deviation from 1/N has positive expectation against 1/N,
because there is a reasonable probability of overweighting the ones that turned
out to win. No algorithm is needed to achieve this.

This module generates portfolios with the SAME magnitude of deviation that the
VQA produces, measured as L1 distance to the equal-weight portfolio, but built
from pure noise: they see no prices, returns or covariances. If they perform
like the VQA, then the VQA's advantage over 1/N is not the algorithm's, it is
the universe's.
"""
from __future__ import annotations

import numpy as np

from vqaudit.weights import distance_to_equal_weight


def tilted_portfolio(n: int, strength: float, rng: np.random.Generator) -> np.ndarray:
    """1/n plus Gaussian noise, clipped to the simplex."""
    w = np.ones(n) / n + strength * rng.normal(size=n) / n
    w = np.clip(w, 0.0, None)
    total = w.sum()
    return np.ones(n) / n if total <= 0 else w / total


def calibrate_strength(n: int, target_l1: float, seed: int = 0,
                       n_draws: int = 2000, tol: float = 1e-3) -> float:
    """Noise strength whose mean L1 distance matches that of the VQA.

    It is found by bisection because the relation between strength and distance
    has no closed form once the clipping to the simplex intervenes. Matching the
    distance is what makes the control fair: two portfolios that stray equally
    far from 1/N, one guided by the data and the other not.
    """
    rng = np.random.default_rng(seed)
    def mean_l1(s):
        return float(np.mean(
            [distance_to_equal_weight(tilted_portfolio(n, s, rng)) for _ in range(n_draws)]
        ))

    lo, hi = 0.0, 1.0
    while mean_l1(hi) < target_l1:
        hi *= 2.0
        if hi > 1e4:
            raise ValueError("the target distance cannot be reached")

    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if mean_l1(mid) < target_l1:
            lo = mid
        else:
            hi = mid
        if hi - lo < tol:
            break
    return 0.5 * (lo + hi)


def random_tilt_strategy(strength: float, seed: int = 0):
    """Backtest strategy that completely ignores the price window.

    The generator is created once and advances between rebalancings, so the
    portfolio changes every month and the turnover is comparable to that of a
    real strategy. Fixing it per rebalancing would give zero turnover and would
    control for nothing.
    """
    rng = np.random.default_rng(seed)

    def strategy(window):
        return tilted_portfolio(window.shape[1], strength, rng), False

    return strategy


def frozen_tilt_strategy(strength: float, seed: int = 0):
    """A single random portfolio, held throughout the backtest.

    It separates two things that get confused: the effect of being tilted away
    from 1/N and the effect of trading. This one trades nothing, so its turnover
    is zero like that of the equal-weight portfolio.
    """
    rng = np.random.default_rng(seed)
    fixed = None

    def strategy(window):
        nonlocal fixed
        if fixed is None:
            fixed = tilted_portfolio(window.shape[1], strength, rng)
        return fixed, False

    return strategy
