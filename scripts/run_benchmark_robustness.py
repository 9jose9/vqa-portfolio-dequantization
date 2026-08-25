"""Depende el benchmark clasico de como se implemente?

El brazo clasico de esta literatura es "Markowitz de maximo Sharpe", pero esa
frase no determina un numero. Hay al menos tres decisiones libres que nadie
reporta:

  - **el solver**: `PyPortfolioOpt` resuelve una reformulacion convexa y despues
    redondea con `clean_weights`; una implementacion directa con SLSQP no
    redondea nada;
  - **el estimador de retorno esperado**: `mean_historical_return` compone
    geometricamente, mientras que lo habitual es promediar y anualizar;
  - **el estimador de covarianza**: con o sin shrinkage.

Importa por dos razones. Primera, el brazo cuantico y el clasico de la
construccion estandar **no comparten estimador de covarianza** --el cuantico usa
la muestral cruda y el clasico Ledoit-Wolf-- lo cual es un confundido que nadie
declara. Segunda, si la ventaja reportada frente a Markowitz es del mismo orden
que la dispersion entre implementaciones razonables de Markowitz, entonces la
comparacion no distingue metodos, igual que ocurria con el orden de los activos.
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
    """El brazo clasico tal como lo escribe la construccion estandar."""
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
        print(f"  {universe} listo ({years[0]}-{years[-1]})")

    df = pd.DataFrame(rows)
    df.to_csv("results/benchmark_robustness.csv", index=False)

    pivot = df.pivot_table(index="universo", columns="estrategia",
                           values="retorno_medio_anual") * 100
    print()
    print("Retorno medio anual (%) por implementacion del brazo clasico")
    print(pivot.to_string(float_format=lambda v: f"{v:8.2f}"))

    classical = [c for c in pivot.columns if c.startswith(("pypfopt", "scipy"))]
    print()
    print(f"{'universo':12s} {'rango entre':>12s} {'ventaja VQA':>12s} {'razon':>8s}")
    print(f"{'':12s} {'markowitz':>12s} {'sobre el mejor':>12s}")
    for universe in pivot.index:
        spread = float(pivot.loc[universe, classical].max()
                       - pivot.loc[universe, classical].min())
        edge = float(pivot.loc[universe, "vqa"] - pivot.loc[universe, classical].max())
        ratio = spread / abs(edge) if abs(edge) > 1e-9 else np.inf
        print(f"{universe:12s} {spread:12.2f} {edge:12.2f} {ratio:8.1f}")


if __name__ == "__main__":
    main()
