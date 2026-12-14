"""The backtest with the missing competitors.

The audited study compares the VQA against a single rival, maximum-Sharpe
Markowitz, and reports five years chosen from those available. Here every year
with a complete window is run, with five classical competitors and several
seeds of the quantum arm, with and without transaction costs.

The competitor that decides the conclusion is `equal_weight`. It is cited in
the article itself (DeMiguel, Garlappi and Uppal (2009), reference [2]) and is
never run. Since the central claim of the article is that the VQA produces
structurally diversified portfolios, comparing against the portfolio that is
diversified by definition is not an extra: it is the test of the hypothesis.
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from vqaudit.backtest import run_years, summarise
from vqaudit.data import first_complete_year, load, window_shrinkage
from vqaudit.stats import (holm_bonferroni, paired_test, sharpe_standard_error)
from vqaudit.strategies import baseline_strategy, vqa_strategy
from vqaudit.paths import RESULTS_DIR, quiet_third_party_warnings

quiet_third_party_warnings()

BASELINE_NAMES = ["equal_weight", "max_sharpe", "min_variance", "risk_parity", "inverse_vol"]


def build(seeds):
    arms = {name: baseline_strategy(name) for name in BASELINE_NAMES}
    for s in seeds:
        arms[f"vqa_seed{s}"] = vqa_strategy(seed=s)
    return arms


def run_universe(universe, years, seeds, cost_bps):
    prices = load(universe)
    arms = build(seeds)
    rows, monthly = [], {}
    for name, fn in arms.items():
        res = run_years(prices, years, fn, cost_bps=cost_bps)
        rows.append(summarise(res, name))
        monthly[name] = np.concatenate([r.monthly_returns for r in res])
    return pd.DataFrame(rows), monthly, prices


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--universes", nargs="+", default=["u5", "u10", "u15"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 0, 1, 2, 3])
    ap.add_argument("--cost-bps", type=float, default=0.0)
    ap.add_argument("--first-year", type=int, default=2016)
    ap.add_argument("--last-year", type=int, default=2024)
    ap.add_argument("--respect-availability", action="store_true",
                    help="start at the first year with a complete 5-year window")
    args = ap.parse_args()

    for universe in args.universes:
        prices = load(universe)
        start = first_complete_year(prices) if args.respect_availability else args.first_year
        years = list(range(start, args.last_year + 1))

        print("=" * 78)
        print(f"UNIVERSE {universe}: {prices.shape[1]} assets, years {years[0]}-{years[-1]}, "
              f"costs {args.cost_bps:.0f} bp")
        if not args.respect_availability:
            for y in years[:3]:
                info = window_shrinkage(prices, y)
                if info["fraction_kept"] < 0.99:
                    print(f"  warning {y}: the window keeps "
                          f"{100*info['fraction_kept']:.0f}% of its rows; "
                          f"incomplete {info['incomplete_assets']}")

        df, monthly, _ = run_universe(universe, years, args.seeds, args.cost_bps)
        df = df.sort_values("aggregate_sharpe", ascending=False)
        print()
        print(df[["strategy", "mean_annual_return", "aggregate_sharpe",
                  "mean_turnover", "positive_years"]].to_string(
            index=False, float_format=lambda v: f"{v:9.4f}"))

        # Paired test of each arm against 1/N, with Holm correction.
        reference = monthly["equal_weight"]
        pvals, detail = {}, {}
        for name, series in monthly.items():
            if name == "equal_weight":
                continue
            t = paired_test(series, reference)
            pvals[name] = t["p"]
            detail[name] = t
        corrected = holm_bonferroni(pvals)

        print()
        print("Paired test against 1/N (monthly), with Holm-Bonferroni:")
        for name in sorted(corrected, key=lambda k: corrected[k]["p"]):
            t, c = detail[name], corrected[name]
            print(f"  {name:16s} diff {t['mean_difference']*100:+7.3f}%/month  "
                  f"t {t['t']:+6.2f}  p {t['p']:.4f}  threshold {c['threshold']:.4f}  "
                  f"{'REJECTS' if c['rejects'] else 'no'}")

        print()
        print("Standard error of the annual Sharpe (Lo 2002), twelve observations per year:")
        for name in ("equal_weight", "max_sharpe", "vqa_seed42"):
            se = sharpe_standard_error(monthly[name][:12])
            print(f"  {name:16s} {se:.3f}")

        # The year range goes in the file name, so that the run that respects
        # data availability and the one starting in 2016 do not share a file:
        # both use zero cost.
        df.to_csv(
            RESULTS_DIR / (f"backtest_{universe}_{int(args.cost_bps)}bps"
                           f"_{years[0]}_{years[-1]}.csv"), index=False)


if __name__ == "__main__":
    main()
