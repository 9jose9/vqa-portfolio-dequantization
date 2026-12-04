"""The best defensible version of the VQA, pre-specified.

A reasonable reader will ask whether the construction fails because it is badly
configured. This module answers: the four weaknesses the analysis itself
identified are corrected, each for a reason stated in advance and none chosen to
improve the result.

1. **Order invariance.** The entangling chain is not symmetric under permutation
   of wires, so the portfolio depends on the order in which the assets are
   listed --a 31-point range in annual return measured--. This is corrected by
   averaging over `n_orders` random orders inside the strategy itself. An
   arbitrary choice is no longer hidden.

2. **Sufficient budget.** The sweep shows the cost saturating around 400 steps,
   not at the usual 100. 400 is used.

3. **Matched covariance estimator.** The standard construction gives Ledoit-Wolf
   to the classical arm and raw sample covariance to the quantum one. It is a
   confounder that penalises the quantum arm, so it is given Ledoit-Wolf too.

4. **Multiple restarts.** Several starting points per order, keeping the one with
   the lowest **training** cost. It is legitimate optimisation: it does not look
   at the evaluation period. Selecting by out-of-sample result would be precisely
   the error this work denounces.

What this module does NOT do is sweep configurations looking for one that wins.
It is a single strategy, fixed before running it, tested against a threshold
declared before looking.
"""
from __future__ import annotations

import numpy as np

from vqaudit.baselines import annual_moments
from vqaudit.fast import optimise_fast

BUDGET = 400
N_ORDERS = 8
N_RESTARTS = 2


def _best_of_restarts(mu, cov, n_assets, budget, seeds):
    """Best of several restarts, chosen by TRAINING cost.

    `optimise_fast` is used, which `tests/test_fast.py` verifies identical to the
    scalar version up to 1e-10. It is the same optimisation, evaluated in batch.
    """
    best_weights, best_cost = None, np.inf
    for seed in seeds:
        weights, cost = optimise_fast(n_assets, mu, cov, budget=budget, seed=seed)
        if cost < best_cost:
            best_cost, best_weights = cost, weights
    return best_weights


def strong_vqa_strategy(
    budget: int = BUDGET,
    n_orders: int = N_ORDERS,
    n_restarts: int = N_RESTARTS,
    shrink: bool = True,
    seed: int = 0,
):
    """Backtest strategy with the four corrections applied."""
    rng = np.random.default_rng(seed)

    def strategy(window):
        n = window.shape[1]
        rets = window.pct_change().dropna()
        if len(rets) < 30:
            return np.ones(n) / n, True

        mu_all, cov_all = annual_moments(rets.to_numpy(), shrink=shrink)

        accumulated = np.zeros(n)
        for _ in range(n_orders):
            order = rng.permutation(n)
            inverse = np.argsort(order)

            mu = mu_all[order]
            cov = cov_all[np.ix_(order, order)]
            seeds = [int(rng.integers(1_000_000)) for _ in range(n_restarts)]

            weights = _best_of_restarts(mu, cov, n, budget, seeds)
            accumulated += weights[inverse]

        weights = accumulated / n_orders
        return weights / weights.sum(), False

    return strategy


def order_invariance_error(strategy, window, n_trials: int = 6, seed: int = 0) -> float:
    """How much the portfolio changes when the assets are relisted.

    With the standard strategy this is large; with the strong one it should fall
    to the scale of the Monte Carlo noise of the average over orders. It is the
    check that correction 1 does what it says.
    """
    rng = np.random.default_rng(seed)
    columns = list(window.columns)
    portfolios = []
    for _ in range(n_trials):
        order = list(rng.permutation(columns))
        weights, _ = strategy(window[order])
        back = {asset: w for asset, w in zip(order, weights)}
        portfolios.append(np.array([back[c] for c in columns]))
    portfolios = np.array(portfolios)
    return float(np.abs(portfolios - portfolios.mean(axis=0)).sum(axis=1).mean())
