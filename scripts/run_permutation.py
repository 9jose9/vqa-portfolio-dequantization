"""The alphabetical order of the tickers changes the portfolio. By how much?

The CNOT chain is not symmetric under permutation of wires, so assigning the
assets to the qubits in one order or another produces different portfolios. In
the audited study that order is fixed by `yfinance`, which returns the columns
alphabetically: a decision that nobody took and nobody reported.

This experiment measures its effect. The full backtest is run under K random
permutations of the asset order. Everything else is identical: same prices,
same dates, same budget, same optimiser seed. The only difference is the order
in which the tickers are written.

If the dispersion across permutations is comparable to the difference the
article reports against its competitors, then that difference does not
distinguish methods: it distinguishes orderings of the alphabet.
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from vqaudit.backtest import run_years, summarise
from vqaudit.data import load
from vqaudit.strategies import baseline_strategy, vqa_strategy
from vqaudit.paths import RESULTS_DIR, quiet_third_party_warnings

quiet_third_party_warnings()


def permuted_run(prices, years, n_perm, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for k in range(n_perm):
        order = list(prices.columns) if k == 0 else list(
            rng.permutation(prices.columns))
        res = run_years(prices[order], years, vqa_strategy())
        s = summarise(res, "vqa")
        s["permutation"] = "alphabetical (as in the article)" if k == 0 else f"random {k}"
        s["order"] = ",".join(order)
        rows.append(s)
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--universe", default="u15")
    ap.add_argument("--n-perm", type=int, default=30)
    ap.add_argument("--first-year", type=int, default=2016)
    ap.add_argument("--last-year", type=int, default=2024)
    args = ap.parse_args()

    prices = load(args.universe)
    years = list(range(args.first_year, args.last_year + 1))
    print(f"universe {args.universe}: {prices.shape[1]} assets, years {years[0]}-{years[-1]}")
    print(f"alphabetical order: {list(prices.columns)}")
    print()

    df = permuted_run(prices, years, args.n_perm)
    df.to_csv(RESULTS_DIR / f"permutation_{args.universe}.csv", index=False)

    alpha = df.iloc[0]
    rest = df.iloc[1:]
    for metric, label in [("mean_annual_return", "mean annual return"),
                          ("aggregate_sharpe", "Aggregate Sharpe"),
                          ("mean_turnover", "mean turnover")]:
        v = rest[metric]
        scale = 100 if "return" in metric else 1
        print(f"{label}")
        print(f"  article order      : {alpha[metric]*scale:8.3f}")
        print(f"  permutations       : mean {v.mean()*scale:8.3f}   sd {v.std(ddof=1)*scale:7.3f}"
              f"   min {v.min()*scale:8.3f}   max {v.max()*scale:8.3f}")
        print(f"  percentile of the alphabetical order: {100*(v < alpha[metric]).mean():5.1f}%")
        print()

    # Context: how far apart are the strategies the article compares?
    ref = {}
    for name in ("equal_weight", "max_sharpe"):
        ref[name] = summarise(run_years(prices, years, baseline_strategy(name)), name)
    spread = abs(ref["equal_weight"]["mean_annual_return"]
                 - ref["max_sharpe"]["mean_annual_return"])
    print(f"For context, the difference in mean return between 1/N and Markowitz "
          f"is {spread*100:.3f} points.")
    print(f"The range opened up by permuting the ticker order is "
          f"{(rest['mean_annual_return'].max()-rest['mean_annual_return'].min())*100:.3f} points.")


if __name__ == "__main__":
    main()
