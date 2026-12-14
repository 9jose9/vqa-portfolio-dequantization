"""A permutation test, not a description.

Measuring and reporting the dispersion under reordering is informative but it
is not a test, and with thirty permutations the minimum attainable p-value
would be 1/31.

Two questions that are easily confused must be kept apart.

**Question 1: is the alphabetical order special?** Null: the orders are
interchangeable. The result under the order used by the article is compared
with the distribution under random orders. The expected answer is that it is
not, and that only says the published number is an arbitrary realisation.

**Question 2: does the METHOD beat 1/N?** Here the order is not part of the
method: it is an arbitrariness that the user does not choose in an informed
way. A practitioner applying this algorithm would obtain an arbitrary order.
The well-defined strategy is therefore the **marginalised** one: average over
orders. Its monthly series is constructed and tested against 1/N with a block
bootstrap and with the Ledoit-Wolf Sharpe test.

Separately, the **dispersion across orders** is reported, which is the measure
of reproducibility: how far from the published number someone repeating the
procedure without the same alphabet would land.
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from vqaudit.backtest import run_years, summarise
from vqaudit.data import first_complete_year, load
from vqaudit.sharpe_test import sharpe_difference_test
from vqaudit.stats import paired_test, stationary_bootstrap_ci
from vqaudit.strategies import baseline_strategy, vqa_strategy
from vqaudit.paths import RESULTS_DIR, quiet_third_party_warnings

quiet_third_party_warnings()


def monthly_series(prices, years, strategy):
    return np.concatenate([r.monthly_returns for r in run_years(prices, years, strategy)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--universe", default="u15")
    ap.add_argument("--n-perm", type=int, default=200)
    ap.add_argument("--first-year", type=int, default=None,
                    help="by default, the first with a complete five-year window")
    ap.add_argument("--last-year", type=int, default=2024)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    prices = load(args.universe)
    start = args.first_year or first_complete_year(prices)
    years = list(range(start, args.last_year + 1))
    columns = list(prices.columns)

    print(f"universe {args.universe}: {len(columns)} assets, years {years[0]}-{years[-1]}")
    print(f"original order: {columns}")
    print(f"{args.n_perm} permutations")
    print()

    reference = monthly_series(prices, years, baseline_strategy("equal_weight"))

    rng = np.random.default_rng(args.seed)
    series, summaries = [], []
    for k in range(args.n_perm + 1):
        order = columns if k == 0 else list(rng.permutation(columns))
        res = run_years(prices[order], years, vqa_strategy())
        s = summarise(res, "vqa")
        s["permutation"] = "original" if k == 0 else k
        summaries.append(s)
        series.append(np.concatenate([r.monthly_returns for r in res]))
        if k % 25 == 0:
            print(f"  {k}/{args.n_perm}")

    observed, permuted = series[0], np.array(series[1:])
    table = pd.DataFrame(summaries)
    table.to_csv(RESULTS_DIR / f"permtest_{args.universe}.csv", index=False)

    # --- Question 1: is the original order special?
    obs_stat = float((observed - reference).mean())
    perm_stats = (permuted - reference).mean(axis=1)
    p_order = float((np.abs(perm_stats) >= abs(obs_stat)).sum() + 1) / (len(perm_stats) + 1)
    print()
    print("QUESTION 1  is the original order special?")
    print(f"  advantage with the original order: {obs_stat*100:+.4f}%/month")
    print(f"  percentile in the null            : {100*(perm_stats < obs_stat).mean():.1f}%")
    print(f"  p (two-sided)                     : {p_order:.4f}")

    # --- Question 2: does the method, marginalised over orders, beat 1/N?
    marginal = permuted.mean(axis=0)
    diff = marginal - reference
    t = paired_test(marginal, reference)
    lo, hi = stationary_bootstrap_ci(diff, n_boot=4000, block=6.0)
    lw = sharpe_difference_test(marginal, reference, n_boot=2000, block=6)

    print()
    print("QUESTION 2  does the order-marginalised method beat 1/N?")
    print(f"  mean difference         : {t['mean_difference']*100:+.4f}%/month")
    print(f"  95% CI block bootstrap  : [{lo*100:+.4f}, {hi*100:+.4f}]  "
          f"includes zero: {lo <= 0 <= hi}")
    print(f"  marginalised Sharpe     : {lw['sharpe_a']:.4f}  against 1/N {lw['sharpe_b']:.4f}")
    print(f"  Ledoit-Wolf p           : {lw['p_bootstrap']:.4f}")

    # --- Reproducibility
    returns = table.iloc[1:]["mean_annual_return"].to_numpy()
    original = float(table.iloc[0]["mean_annual_return"])
    print()
    print("REPRODUCIBILITY  what someone not using the same order obtains")
    print(f"  published with the original order: {original*100:.2f}%")
    print(f"  90% interval across orders      : "
          f"[{np.quantile(returns, 0.05)*100:.2f}%, {np.quantile(returns, 0.95)*100:.2f}%]")
    print(f"  full range                      : "
          f"[{returns.min()*100:.2f}%, {returns.max()*100:.2f}%]")


if __name__ == "__main__":
    main()
