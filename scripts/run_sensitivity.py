"""Sensitivity to the two free choices of the analysis.

Neither is determined by the data; both are choices made in the analysis. If
the conclusions depended on them, they would be conclusions about those choices.

**Bootstrap block length.** Fixed at 6 months. Too short, it destroys the serial
dependence one wants to preserve; too long, it reduces the effective number of
blocks and widens the interval for no reason.

**Bandwidth of the HAC estimator** of the Sharpe test. By default it follows
the `T^(1/3)` rule, which is a convention, not a result.

The conclusions are reported (whether the interval includes zero, whether the
statistic exceeds the threshold) and not only the numbers, because what matters
is whether the decision changes.
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from vqaudit.backtest import run_years
from vqaudit.data import load
from vqaudit.sharpe_test import sharpe_difference_se, sharpe_difference_test
from vqaudit.stats import stationary_bootstrap_ci
from vqaudit.strategies import baseline_strategy, vqa_strategy
from vqaudit.paths import RESULTS_DIR, quiet_third_party_warnings

quiet_third_party_warnings()

BLOCKS = [1, 3, 6, 12, 24]
BANDWIDTHS = [1, 3, 6, 12, None]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--universe", default="broad")
    ap.add_argument("--first-year", type=int, default=2006)
    args = ap.parse_args()

    threshold = float(json.loads(
        (RESULTS_DIR / f"threshold_{args.universe}.json").read_text())["deflated_threshold_z"])

    prices = load(args.universe)
    years = list(range(args.first_year, 2025))
    reference = np.concatenate([r.monthly_returns for r in run_years(
        prices, years, baseline_strategy("equal_weight"))])
    values = np.concatenate([r.monthly_returns for r in run_years(
        prices, years, vqa_strategy())])
    diff = values - reference

    print(f"universe {args.universe}, {len(diff)} months, threshold z = {threshold:.4f}")
    print()

    print("SENSITIVITY TO THE BOOTSTRAP BLOCK LENGTH")
    print(f"{'block':>7s} {'95% CI lower':>14s} {'95% CI upper':>14s} {'includes 0':>10s}")
    rows = []
    for block in BLOCKS:
        lo, hi = stationary_bootstrap_ci(diff, n_boot=4000, block=float(block), seed=0)
        rows.append({"parameter": "block", "value": block, "lo": lo, "hi": hi,
                     "includes_zero": bool(lo <= 0 <= hi)})
        print(f"{block:7d} {lo*100:14.4f} {hi*100:14.4f} {str(lo <= 0 <= hi):>10s}")

    print()
    print("SENSITIVITY TO THE HAC BANDWIDTH OF THE SHARPE TEST")
    print(f"{'band':>7s} {'std error':>13s} {'z':>8s} {'exceeds thr.':>14s}")
    for bandwidth in BANDWIDTHS:
        se = sharpe_difference_se(values, reference, bandwidth=bandwidth)
        out = sharpe_difference_test(values, reference, n_boot=1500,
                                     bandwidth=bandwidth)
        label = "T^(1/3)" if bandwidth is None else str(bandwidth)
        rows.append({"parameter": "hac_bandwidth", "value": label,
                     "standard_error": se, "z": out["statistic"],
                     "exceeds": bool(out["statistic"] > threshold)})
        print(f"{label:>7s} {se:13.5f} {out['statistic']:8.3f} "
              f"{str(out['statistic'] > threshold):>14s}")

    pd.DataFrame(rows).to_csv(RESULTS_DIR / f"sensitivity_{args.universe}.csv", index=False)

    blocks = [r for r in rows if r["parameter"] == "block"]
    bands = [r for r in rows if r["parameter"] == "hac_bandwidth"]
    print()
    print(f"the interval conclusion changes with the block   : "
          f"{len({r['includes_zero'] for r in blocks}) > 1}")
    print(f"the test conclusion changes with the bandwidth  : "
          f"{len({r['exceeds'] for r in bands}) > 1}")


if __name__ == "__main__":
    main()
