"""The five universes, and an availability audit.

The audited study declares a 2000-2024 backtest, but several of its assets are ETFs
that did not exist in 2000. `availability` makes this explicit, and
`first_complete_year` computes the first year whose five-year training window
is complete. Every result before that date rests on a window that
`pct_change().dropna()` has silently shrunk, because `dropna` removes the whole
row as soon as one asset is missing.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

UNIVERSES: dict[str, list[str]] = {
    "u5": ["VOO", "VXUS", "BND", "BNDX", "GLD"],
    "u10": ["VOO", "VXUS", "BND", "BNDX", "VNQ", "GLD", "AAPL", "MSFT", "NVDA", "JNJ"],
    "u15": ["VOO", "VXUS", "BND", "BNDX", "VNQ", "GLD", "AAPL", "MSFT", "NVDA",
            "JNJ", "MRK", "XOM", "WMT", "PG", "JPM"],
    # The nine original sector SPDRs. This is not a universe of the audited
    # paper, and that is precisely why it matters: it serves to check whether
    # the mechanism depends on that universe or belongs to the method.
    #
    # It has two properties that the other three lack. First, it contains no
    # individual companies selected with hindsight, whereas u5, u10 and u15 were
    # written in 2025 and contain NVDA. The funds themselves were not chosen by
    # a point-in-time rule, so the survival of the funds is not excluded.
    # Second, they trade without interruption since 1999, so the sample grows
    # from nine useful years to twenty-five.
    "sectores": ["XLK", "XLF", "XLE", "XLV", "XLI", "XLP", "XLY", "XLU", "XLB"],
    # A large universe of index funds: iShares country ETFs (1996) plus SPDR
    # sector ETFs (1998) plus three broad indices. Thirty-two assets, all alive
    # since July 2000, with 2006 the first year with a complete window.
    #
    # These are country and sector indices, not companies chosen for having
    # performed well; as above, fund survival is not excluded. Size matters in itself,
    # because the scaling law predicts that the bias towards 1/N GROWS with the
    # number of assets: at n = 32 the cumulative product of cosines is worth
    # e^-16 in the tail, so almost all weights should be indistinguishable from
    # one another.
    "amplio": ["EWA", "EWC", "EWD", "EWG", "EWH", "EWI", "EWJ", "EWK", "EWL",
               "EWM", "EWN", "EWO", "EWP", "EWQ", "EWS", "EWU", "EWW", "EWY",
               "EWZ", "EZU", "IWM", "QQQ", "SPY", "XLB", "XLE", "XLF", "XLI",
               "XLK", "XLP", "XLU", "XLV", "XLY"],
}

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def download(name: str, start="1999-01-01", end="2024-12-31") -> pd.DataFrame:
    import yfinance as yf

    df = yf.download(UNIVERSES[name], start=start, end=end,
                     auto_adjust=True, progress=False)["Close"]
    DATA_DIR.mkdir(exist_ok=True)
    df.to_csv(DATA_DIR / f"prices_{name}.csv")
    return df


def load(name: str) -> pd.DataFrame:
    path = DATA_DIR / f"prices_{name}.csv"
    if not path.exists():
        return download(name)
    return pd.read_csv(path, index_col=0, parse_dates=True)


def availability(prices: pd.DataFrame) -> pd.DataFrame:
    """First quote of each asset, in the order in which the columns arrive.

    The order matters and so it is reported: `yfinance` returns the columns
    sorted alphabetically, and that is the order in which assets are assigned to
    the circuit wires.
    """
    rows = []
    for position, col in enumerate(prices.columns):
        first = prices[col].first_valid_index()
        rows.append({"posicion_cable": position, "activo": col,
                     "primera_cotizacion": None if first is None else first.date()})
    return pd.DataFrame(rows)


def first_complete_year(prices: pd.DataFrame, window_years: int = 5) -> int:
    complete = prices.dropna()
    if complete.empty:
        raise ValueError("no date has all assets available")
    return int(complete.index[0].year) + window_years


def window_shrinkage(prices: pd.DataFrame, year: int, window_years: int = 5) -> dict:
    """How much sample the window of a year loses because of NaNs."""
    end = pd.Timestamp(f"{year}-01-01") - pd.DateOffset(days=1)
    win = prices.loc[end - pd.DateOffset(years=window_years): end]
    surviving = len(win.pct_change().dropna())
    return {
        "year": year,
        "filas_nominales": int(len(win)),
        "filas_efectivas": int(surviving),
        "fraccion_conservada": float(surviving / max(len(win), 1)),
        "activos_incompletos": [c for c in win.columns if win[c].isna().any()],
    }
