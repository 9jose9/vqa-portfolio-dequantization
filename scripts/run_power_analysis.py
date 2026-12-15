"""What effect could we have detected, on the real data.

It is run on the sector universe, which has the largest sample (252 months) and
is therefore the most favourable, and on the 15-asset universe for comparison.
If the minimum detectable effect is already large in the first, it is larger
still in the inherited universes.

It needs the price data and overwrites `results/power_analysis.csv`.
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from vqaudit.backtest import run_years
from vqaudit.data import first_complete_year, load
from vqaudit.power import summarise
from vqaudit.strategies import baseline_strategy, vqa_strategy
from vqaudit.paths import RESULTS_DIR, quiet_third_party_warnings

quiet_third_party_warnings()

BASELINES = ["max_sharpe", "min_variance", "risk_parity", "inverse_vol"]


def main():
    argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    declaration = json.loads((RESULTS_DIR / "threshold_sector.json").read_text())
    thresholds = {
        "nominal": float(declaration["undeflated_threshold_z"]),
        "deflated": float(declaration["deflated_threshold_z"]),
    }
    print(f"thresholds: nominal {thresholds['nominal']:.4f}, "
          f"deflated {thresholds['deflated']:.4f}")
    print()

    rows = []
    for universe in ("u15", "sector"):
        prices = load(universe)
        years = list(range(first_complete_year(prices), 2025))
        reference = np.concatenate([
            r.monthly_returns for r in run_years(prices, years,
                                                 baseline_strategy("equal_weight"))])

        arms = {"vqa": vqa_strategy()}
        arms.update({name: baseline_strategy(name) for name in BASELINES})

        for name, fn in arms.items():
            values = np.concatenate([r.monthly_returns
                                     for r in run_years(prices, years, fn)])
            out = summarise(values, reference, thresholds)
            out.update({"universe": universe, "strategy": name})
            rows.append(out)
            print(f"  {universe:9s} {name:12s} done")

    df = pd.DataFrame(rows)
    df.to_csv(RESULTS_DIR / "power_analysis.csv", index=False)

    print()
    print(f"{'universe':10s} {'strategy':12s} {'months':>6s} {'obs diff':>9s} "
          f"{'MDE nom':>9s} {'MDE defl':>9s} {'power':>9s}")
    for _, r in df.iterrows():
        print(f"{r['universe']:10s} {r['strategy']:12s} {r['months']:6d} "
              f"{r['observed_difference']:+9.4f} {r['mde_nominal']:9.4f} "
              f"{r['mde_deflated']:9.4f} {r['power_deflated']:9.4f}")

    print()
    print("Months needed to detect the OBSERVED effect, after deflation:")
    for _, r in df.iterrows():
        needed = r["months_for_observed_deflated"]
        if np.isfinite(needed):
            print(f"  {r['universe']:9s} {r['strategy']:12s} "
                  f"{needed:10.0f} months = {needed/12:7.0f} years")


if __name__ == "__main__":
    main()
