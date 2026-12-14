"""The VQA beats 1/N. Does noise calibrated to the same deviation beat it too?

The advantage of the VQA over the equal-weight portfolio survives Holm in the
fifteen-asset universe. Before attributing it to the algorithm, the simplest
explanation must be ruled out: the universe was chosen in 2025 and contains
survivors, so any deviation from 1/N has positive expectation against 1/N.

A noise is calibrated whose mean L1 distance to the equal-weight portfolio
matches that of the VQA, and the same backtest is run. If the noise performs
equally, the advantage is not due to the algorithm.
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from vqaudit.backtest import run_years, summarise
from vqaudit.data import load
from vqaudit.random_tilt import (calibrate_strength, frozen_tilt_strategy,
                                 random_tilt_strategy)
from vqaudit.stats import holm_bonferroni, paired_test
from vqaudit.strategies import baseline_strategy, vqa_strategy
from vqaudit.weights import equal_weight_fraction
from vqaudit.paths import RESULTS_DIR, quiet_third_party_warnings

quiet_third_party_warnings()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--universe", default="u15")
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4, 5, 6, 7])
    ap.add_argument("--first-year", type=int, default=2016)
    ap.add_argument("--last-year", type=int, default=2024)
    args = ap.parse_args()

    prices = load(args.universe)
    n = prices.shape[1]
    years = list(range(args.first_year, args.last_year + 1))

    # 1. How far the VQA deviates from 1/N, on average, over the backtest.
    vqa_res = run_years(prices, years, vqa_strategy())
    target = float(np.mean([
        np.abs(w - 1.0 / n).sum() for r in vqa_res for w in r.weights.values()
    ]))
    strength = calibrate_strength(n, target)
    print(f"universe {args.universe}: {n} assets, years {years[0]}-{years[-1]}")
    print(f"mean L1 distance of the VQA to 1/N : {target:.4f}")
    print(f"equivalent noise strength          : {strength:.4f}")
    print()

    arms = {"vqa_seed42": vqa_strategy(), "equal_weight": baseline_strategy("equal_weight")}
    for s in args.seeds:
        arms[f"rotating_noise_s{s}"] = random_tilt_strategy(strength, seed=s)
        arms[f"fixed_noise_s{s}"] = frozen_tilt_strategy(strength, seed=s)

    rows, monthly = [], {}
    for name, fn in arms.items():
        res = run_years(prices, years, fn)
        record = summarise(res, name)
        record["equal_weight_share"] = float(np.mean(
            [equal_weight_fraction(w) for r in res for w in r.weights.values()]))
        rows.append(record)
        monthly[name] = np.concatenate([r.monthly_returns for r in res])

    df = pd.DataFrame(rows)
    df.to_csv(RESULTS_DIR / f"random_tilt_{args.universe}.csv", index=False)

    def block(prefix):
        sub = df[df["strategy"].str.startswith(prefix)]
        return sub["mean_annual_return"], sub["aggregate_sharpe"]

    print(df[["strategy", "mean_annual_return", "aggregate_sharpe",
              "mean_turnover", "equal_weight_share"]].to_string(
        index=False, float_format=lambda v: f"{v:9.4f}"))

    vqa_ret = float(df.loc[df["strategy"] == "vqa_seed42", "mean_annual_return"].iloc[0])
    vqa_sh = float(df.loc[df["strategy"] == "vqa_seed42", "aggregate_sharpe"].iloc[0])
    eq_ret = float(df.loc[df["strategy"] == "equal_weight", "mean_annual_return"].iloc[0])
    eq_sh = float(df.loc[df["strategy"] == "equal_weight", "aggregate_sharpe"].iloc[0])

    print()
    for label, prefix in [("rotating noise", "rotating_noise"), ("fixed noise", "fixed_noise")]:
        ret, sh = block(prefix)
        print(f"{label}: return {ret.mean()*100:6.2f}% (sd {ret.std(ddof=1)*100:5.2f})   "
              f"Sharpe {sh.mean():.3f} (sd {sh.std(ddof=1):.3f})")
        print(f"  the VQA ranks at percentile {100*(ret < vqa_ret).mean():5.1f}% in return "
              f"and {100*(sh < vqa_sh).mean():5.1f}% in Sharpe against this noise")
        print(f"  fraction of the noise that beats 1/N: return "
              f"{100*(ret > eq_ret).mean():5.1f}%, Sharpe {100*(sh > eq_sh).mean():5.1f}%")

    pvals = {name: paired_test(series, monthly["equal_weight"])["p"]
             for name, series in monthly.items() if name != "equal_weight"}
    corrected = holm_bonferroni(pvals)
    rejecting = [k for k, v in corrected.items() if v["rejects"]]
    print()
    print(f"Arms that beat 1/N with Holm: {len(rejecting)} of {len(pvals)}")
    for name in rejecting:
        print(f"  {name}")


if __name__ == "__main__":
    main()
