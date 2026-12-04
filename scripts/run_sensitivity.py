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
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from vqaudit.backtest import run_years
from vqaudit.data import load
from vqaudit.sharpe_test import sharpe_difference_se, sharpe_difference_test
from vqaudit.stats import stationary_bootstrap_ci
from vqaudit.strategies import baseline_strategy, vqa_strategy

warnings.filterwarnings("ignore")

BLOCKS = [1, 3, 6, 12, 24]
BANDWIDTHS = [1, 3, 6, 12, None]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--universe", default="amplio")
    ap.add_argument("--first-year", type=int, default=2006)
    args = ap.parse_args()

    threshold = float(json.loads(
        Path(f"results/threshold_{args.universe}.json").read_text())["umbral_deflactado_z"])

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
        rows.append({"parametro": "bloque", "valor": block, "lo": lo, "hi": hi,
                     "incluye_cero": bool(lo <= 0 <= hi)})
        print(f"{block:7d} {lo*100:14.4f} {hi*100:14.4f} {str(lo <= 0 <= hi):>10s}")

    print()
    print("SENSITIVITY TO THE HAC BANDWIDTH OF THE SHARPE TEST")
    print(f"{'band':>7s} {'std error':>13s} {'z':>8s} {'exceeds thr.':>14s}")
    for bandwidth in BANDWIDTHS:
        se = sharpe_difference_se(values, reference, bandwidth=bandwidth)
        out = sharpe_difference_test(values, reference, n_boot=1500,
                                     bandwidth=bandwidth)
        label = "T^(1/3)" if bandwidth is None else str(bandwidth)
        rows.append({"parametro": "banda_hac", "valor": label,
                     "error_tipico": se, "z": out["estadistico"],
                     "supera": bool(out["estadistico"] > threshold)})
        print(f"{label:>7s} {se:13.5f} {out['estadistico']:8.3f} "
              f"{str(out['estadistico'] > threshold):>14s}")

    pd.DataFrame(rows).to_csv(f"results/sensitivity_{args.universe}.csv", index=False)

    blocks = [r for r in rows if r["parametro"] == "bloque"]
    bands = [r for r in rows if r["parametro"] == "banda_hac"]
    print()
    print(f"the interval conclusion changes with the block   : "
          f"{len({r['incluye_cero'] for r in blocks}) > 1}")
    print(f"the test conclusion changes with the bandwidth  : "
          f"{len({r['supera'] for r in bands}) > 1}")


if __name__ == "__main__":
    main()
