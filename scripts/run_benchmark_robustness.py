"""Does the classical benchmark depend on how it is implemented?

The classical arm of this literature is "maximum-Sharpe Markowitz", but that
phrase does not determine a number. There are at least three free decisions
that nobody reports:

  - **the solver**: `PyPortfolioOpt` solves a convex reformulation and then
    rounds with `clean_weights`; a direct SLSQP implementation rounds nothing;
  - **the expected-return estimator**: `mean_historical_return` compounds
    geometrically, whereas the usual practice is to average and annualise;
  - **the covariance estimator**: with or without shrinkage.

It matters for two reasons. First, the quantum arm and the classical arm of the
standard construction **do not share a covariance estimator** (the quantum one
uses the raw sample covariance and the classical one Ledoit-Wolf), which is a
confounder that nobody declares. Second, if the reported advantage over
Markowitz is of the same order as the dispersion across reasonable
implementations of Markowitz, then the comparison does not distinguish methods,
just as happened with the asset order.
"""
from __future__ import annotations

import argparse
import warnings

import numpy as np
import pandas as pd
from pypfopt import expected_returns, risk_models
from pypfopt.efficient_frontier import EfficientFrontier

from vqaudit.backtest import run_years, summarise
from vqaudit.baselines import annual_moments
from vqaudit.baselines import max_sharpe as scipy_max_sharpe
from vqaudit.data import first_complete_year, load
from vqaudit.strategies import baseline_strategy, vqa_strategy

warnings.filterwarnings("ignore")


def pypfopt_arm(shrink=True, geometric=True):
    """The classical arm as written by the standard construction."""
    def strategy(window):
        try:
            S = (risk_models.CovarianceShrinkage(window).ledoit_wolf() if shrink
                 else risk_models.sample_cov(window))
            mu = (expected_returns.mean_historical_return(window) if geometric
                  else expected_returns.mean_historical_return(window, compounding=False))
            ef = EfficientFrontier(mu, S)
            ef.max_sharpe()
            w = ef.clean_weights()
            return np.array([w[c] for c in window.columns], dtype=float), False
        except Exception:
            n = window.shape[1]
            return np.ones(n) / n, True
    return strategy


def scipy_arm(shrink=True):
    def strategy(window):
        rets = window.pct_change().dropna()
        if len(rets) < 30:
            n = window.shape[1]
            return np.ones(n) / n, True
        return scipy_max_sharpe(rets.to_numpy(), shrink=shrink)
    return strategy


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--universes", nargs="+", default=["u5", "u10", "u15", "sectores"])
    ap.add_argument("--last-year", type=int, default=2024)
    args = ap.parse_args()

    arms = {
        "pypfopt_lw_geom": pypfopt_arm(shrink=True, geometric=True),
        "pypfopt_lw_arit": pypfopt_arm(shrink=True, geometric=False),
        "pypfopt_muestral": pypfopt_arm(shrink=False, geometric=True),
        "scipy_lw": scipy_arm(shrink=True),
        "scipy_muestral": scipy_arm(shrink=False),
        "equiponderada": baseline_strategy("equal_weight"),
        "vqa": vqa_strategy(),
    }

    rows = []
    for universe in args.universes:
        prices = load(universe)
        years = list(range(first_complete_year(prices), args.last_year + 1))
        for name, fn in arms.items():
            s = summarise(run_years(prices, years, fn), name)
            s["universo"] = universe
            rows.append(s)
        print(f"  {universe} done ({years[0]}-{years[-1]})")

    df = pd.DataFrame(rows)
    df.to_csv("results/benchmark_robustness.csv", index=False)

    pivot = df.pivot_table(index="universo", columns="estrategia",
                           values="retorno_medio_anual") * 100
    print()
    print("Mean annual return (%) by implementation of the classical arm")
    print(pivot.to_string(float_format=lambda v: f"{v:8.2f}"))

    classical = [c for c in pivot.columns if c.startswith(("pypfopt", "scipy"))]
    print()
    print(f"{'universe':12s} {'range across':>12s} {'VQA edge':>12s} {'ratio':>8s}")
    print(f"{'':12s} {'markowitz':>12s} {'over the best':>12s}")
    for universe in pivot.index:
        spread = float(pivot.loc[universe, classical].max()
                       - pivot.loc[universe, classical].min())
        edge = float(pivot.loc[universe, "vqa"] - pivot.loc[universe, classical].max())
        ratio = spread / abs(edge) if abs(edge) > 1e-9 else np.inf
        print(f"{universe:12s} {spread:12.2f} {edge:12.2f} {ratio:8.1f}")


if __name__ == "__main__":
    main()
