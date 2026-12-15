"""Rolling backtest, following the protocol of the audited study.

Its design is kept --rebalancing on the first day of each month, five-year
training window, geometric compounding within the month-- so that differences
from its figures do not come from the engine. Two things it lacks are added:
transaction costs, without which a claim about turnover cannot be evaluated,
and a record of the realised turnover.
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
    final_held: np.ndarray | None = None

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
    track_drift: bool = False,
    initial_held: np.ndarray | None = None,
    buy_and_hold: bool = False,
    execution_lag: int = 0,
) -> YearResult:
    """Rolling backtest for one year.

    `track_drift` decides what the turnover is measured against. With `False`
    --the inherited value-- the held portfolio is the previous month's TARGET
    weight, so a strategy whose target does not change records zero turnover.
    That is why 1/N comes out at exactly 0.000, which is impossible: prices move
    within the month and returning to equal weight requires trading.

    With `True` the held portfolio is the one left by prices, `w_i (1+r_i)`
    renormalised, which is the turnover a manager would actually pay. It is
    an option and not the default so that the inherited computation stays
    available; the 10 bp figures of the article use `True`.

    `initial_held` is the portfolio held when the year starts. With `None`
    --the inherited value-- the January rebalance is not charged, because the
    year starts from nothing. `run_years(..., carry_over=True)` passes the
    portfolio left by the previous December, so that every rebalance after the
    first of the whole backtest is charged.

    `buy_and_hold` decides how the return within the month is computed. With
    `False` --the inherited value-- the daily portfolio return uses the target
    weights every day and is compounded, which amounts to rebalancing to the
    target daily at no cost. With `True` the portfolio is bought at the target
    weights and left alone until the next rebalance, so its monthly return is
    `sum_i w_i (growth_i - 1)`. That is the return of the portfolio whose drift
    `track_drift` measures.

    `execution_lag` is the number of trading days between the close that ends
    the estimation window and the close at which the portfolio is bought. With
    0 --the inherited value-- they are the same close, so the portfolio earns
    the return of the first trading day of the month. With 1 it is bought at the
    close of that day and held until the close of the first trading day of the
    next month. The weights do not change.
    """
    returns = prices.pct_change()
    n_assets = prices.shape[1]

    held = initial_held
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

        first, after = returns.index.searchsorted([month, month + pd.DateOffset(months=1)])
        block = returns.iloc[first + execution_lag: after + execution_lag]
        if len(block) == 0:
            monthly.append(0.0)
            held = w
        else:
            growth = (1.0 + block.fillna(0.0)).prod(axis=0).to_numpy(dtype=float)
            if buy_and_hold:
                gross = float(w @ growth - 1.0)
            else:
                gross = float((1.0 + (block * w).sum(axis=1)).prod() - 1.0)
            monthly.append(gross - turnover * cost_bps / 1e4)
            if track_drift:
                drifted = w * growth
                total = drifted.sum()
                held = drifted / total if total > 0 else w
            else:
                held = w

    return YearResult(year, np.array(monthly), np.array(turnovers), weights, fallbacks,
                      final_held=held)


def run_years(prices, years, weight_fn, carry_over: bool = False, **kw) -> list[YearResult]:
    """Run consecutive years.

    With `carry_over=False` --the inherited value-- each year starts with no
    holdings and its January rebalance costs nothing. With `True` each year
    starts from the portfolio the previous one ended with.
    """
    results, held = [], None
    for y in years:
        r = run_year(prices, y, weight_fn, initial_held=held if carry_over else None, **kw)
        held = r.final_held
        results.append(r)
    return results


def summarise(results: list[YearResult], label: str) -> dict:
    monthly = np.concatenate([r.monthly_returns for r in results])
    return {
        "strategy": label,
        "years": len(results),
        "mean_annual_return": float(np.mean([r.total_return for r in results])),
        "aggregate_sharpe": float(monthly.mean() * 12 / (monthly.std(ddof=1) * np.sqrt(12) + 1e-12)),
        "mean_annual_sharpe": float(np.mean([r.sharpe for r in results])),
        "mean_turnover": float(np.mean([r.mean_turnover for r in results])),
        "positive_years": float(np.mean([r.total_return > 0 for r in results])),
        "fallbacks": int(sum(r.fallbacks for r in results)),
    }
