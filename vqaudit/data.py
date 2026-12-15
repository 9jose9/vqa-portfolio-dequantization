"""The five universes, and an availability audit.

The audited study declares a 2000-2024 backtest, but several of its assets are ETFs
that did not exist in 2000. `availability` makes this explicit, and
`first_complete_year` gives the year of the first date on which every asset has
a price, plus five. Every result before that year rests on a window that
`pct_change().dropna()` has silently shrunk, because `dropna` removes the whole
row as soon as one asset is missing. In that year itself the windows of the
first months are still short of five years, by the months that separate
1 January from the date on which the youngest asset was listed.
"""
from __future__ import annotations

import hashlib
import sys

import pandas as pd

from vqaudit.paths import DATA_DIR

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
    "sector": ["XLK", "XLF", "XLE", "XLV", "XLI", "XLP", "XLY", "XLU", "XLB"],
    # A large universe of index funds: iShares country ETFs (1996) plus SPDR
    # sector ETFs (1998) plus three broad indices. Thirty-two assets, all alive
    # since 31 July 2000. `first_complete_year` gives 2005, but the windows
    # of January to July 2005 start before that date; 2006 is the first year
    # in which every window is complete, and the battery of this universe was
    # run from 2006.
    #
    # These are country and sector indices, not companies chosen for having
    # performed well; as above, fund survival is not excluded. Size matters in itself,
    # because the scaling law predicts that the bias towards 1/N GROWS with the
    # number of assets: at n = 32 the cumulative product of cosines is worth
    # e^-16 in the tail, so almost all weights should be indistinguishable from
    # one another.
    "broad": ["EWA", "EWC", "EWD", "EWG", "EWH", "EWI", "EWJ", "EWK", "EWL",
               "EWM", "EWN", "EWO", "EWP", "EWQ", "EWS", "EWU", "EWW", "EWY",
               "EWZ", "EZU", "IWM", "QQQ", "SPY", "XLB", "XLE", "XLF", "XLI",
               "XLK", "XLP", "XLU", "XLV", "XLY"],
}



# Start of each request, consistent with the first row of the snapshot whose
# digests are in data/SHA256SUMS (see data/README.md).
SNAPSHOT_START = {"u5": "2000-01-01", "u10": "2000-01-01", "u15": "2000-01-01",
                  "sector": "1999-01-01", "broad": "1995-01-01"}


def download(name: str, start: str | None = None, end="2024-12-31") -> pd.DataFrame:
    """Retrieve a universe from the vendor and store it in `data/`.

    A fresh download does not reproduce the snapshot exactly: the vendor
    recomputes adjusted prices. `data/README.md` explains what to expect.
    """
    import yfinance as yf

    df = yf.download(UNIVERSES[name], start=start or SNAPSHOT_START[name], end=end,
                     auto_adjust=True, progress=False)["Close"]
    DATA_DIR.mkdir(exist_ok=True)
    df.to_csv(DATA_DIR / f"prices_{name}.csv")
    return df


def matches_snapshot(name: str) -> bool:
    """Whether the stored prices are the ones behind the published results."""
    file = f"prices_{name}.csv"
    digests = (DATA_DIR / "SHA256SUMS").read_text(encoding="utf-8").split()
    expected = dict(zip(digests[1::2], digests[0::2]))[file]
    return hashlib.sha256((DATA_DIR / file).read_bytes()).hexdigest() == expected


def load(name: str) -> pd.DataFrame:
    """Prices of a universe, with a notice if they are not those of the article."""
    path = DATA_DIR / f"prices_{name}.csv"
    if not path.exists():
        print(f"{path.name} not found in data/: downloading it from the vendor. "
              "The result will not match data/SHA256SUMS exactly "
              "(see data/README.md).", file=sys.stderr)
        return download(name)
    if not matches_snapshot(name):
        print(f"{path.name} does not match data/SHA256SUMS: the results will differ "
              "from the published ones (see data/README.md).", file=sys.stderr)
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
        rows.append({"wire_position": position, "asset": col,
                     "first_quote": None if first is None else first.date()})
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
        "nominal_rows": int(len(win)),
        "effective_rows": int(surviving),
        "fraction_kept": float(surviving / max(len(win), 1)),
        "incomplete_assets": [c for c in win.columns if win[c].isna().any()],
    }
