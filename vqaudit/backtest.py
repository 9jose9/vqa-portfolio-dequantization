"""Backtest rodante, con el protocolo del articulo auditado.

Se conserva su diseno --rebalanceo el primer dia de cada mes, ventana de
entrenamiento de cinco anos, composicion geometrica dentro del mes-- para que
las diferencias con sus cifras no vengan del motor. Se anaden dos cosas que no
tiene: costes de transaccion, sin los cuales una afirmacion sobre turnover no se
puede evaluar, y el registro del turnover realizado.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import pandas as pd

WeightFn = Callable[[np.ndarray], tuple[np.ndarray, bool]]


@dataclass
class YearResult:
    year: int
    monthly_returns: np.ndarray
    turnovers: np.ndarray
    weights: dict[str, np.ndarray] = field(default_factory=dict)
    fallbacks: int = 0

    @property
    def total_return(self) -> float:
        return float((1.0 + self.monthly_returns).prod() - 1.0)

    @property
    def volatility(self) -> float:
        return float(self.monthly_returns.std(ddof=1) * np.sqrt(12))

    @property
    def sharpe(self) -> float:
        vol = self.monthly_returns.std(ddof=1) * np.sqrt(12)
        return float(self.monthly_returns.mean() * 12 / (vol + 1e-12))

    @property
    def mean_turnover(self) -> float:
        return float(self.turnovers[1:].mean()) if len(self.turnovers) > 1 else 0.0


def run_year(
    prices: pd.DataFrame,
    year: int,
    weight_fn: WeightFn,
    window_years: int = 5,
    cost_bps: float = 0.0,
    min_rows: int = 252,
) -> YearResult:
    returns = prices.pct_change()
    n_assets = prices.shape[1]

    held = None
    monthly, turnovers, weights, fallbacks = [], [], {}, 0

    for month in pd.date_range(f"{year}-01-01", f"{year}-12-31", freq="MS"):
        end = month - pd.DateOffset(days=1)
        window = prices.loc[end - pd.DateOffset(years=window_years): end]

        if window.shape[0] < min_rows:
            w = np.ones(n_assets) / n_assets if held is None else held
            fallbacks += 1
        else:
            w, fell_back = weight_fn(window)
            fallbacks += int(fell_back)

        turnover = 0.0 if held is None else float(np.abs(w - held).sum())
        turnovers.append(turnover)
        weights[month.strftime("%Y-%m")] = w

        block = returns.loc[month: month + pd.DateOffset(months=1) - pd.DateOffset(days=1)]
        if len(block) == 0:
            monthly.append(0.0)
        else:
            gross = float((1.0 + (block * w).sum(axis=1)).prod() - 1.0)
            monthly.append(gross - turnover * cost_bps / 1e4)
        held = w

    return YearResult(year, np.array(monthly), np.array(turnovers), weights, fallbacks)


def run_years(prices, years, weight_fn, **kw) -> list[YearResult]:
    return [run_year(prices, y, weight_fn, **kw) for y in years]


def summarise(results: list[YearResult], label: str) -> dict:
    monthly = np.concatenate([r.monthly_returns for r in results])
    return {
        "estrategia": label,
        "anos": len(results),
        "retorno_medio_anual": float(np.mean([r.total_return for r in results])),
        "sharpe_agregado": float(monthly.mean() * 12 / (monthly.std(ddof=1) * np.sqrt(12) + 1e-12)),
        "sharpe_medio_anual": float(np.mean([r.sharpe for r in results])),
        "turnover_medio": float(np.mean([r.mean_turnover for r in results])),
        "anos_positivos": float(np.mean([r.total_return > 0 for r in results])),
        "fallbacks": int(sum(r.fallbacks for r in results)),
    }
