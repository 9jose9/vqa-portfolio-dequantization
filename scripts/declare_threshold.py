"""Fix the deflated threshold BEFORE running the strong VQA.

The order is not a detail. Declaring the threshold after seeing the result
turns any test into a rationalisation, and this work rests precisely on that
distinction.

The correlation between configurations is estimated from the series already
computed, which are the ones that exist before this experiment. The number of
configurations is that of the ledger plus one: the strong VQA is ONE
pre-specified configuration, not a search. The full count for the project is
used, and not only that of this comparison, because the design of the strong
VQA is informed by everything explored before, and pretending otherwise would
understate the search.
"""
from __future__ import annotations

import argparse
import json

import numpy as np

from vqaudit.backtest import run_years
from vqaudit.data import first_complete_year, load
from vqaudit.deflation import average_correlation, critical_z, effective_trials
from vqaudit.strategies import baseline_strategy, vqa_strategy
from vqaudit.paths import RESULTS_DIR, quiet_third_party_warnings

quiet_third_party_warnings()

BASELINES = ["equal_weight", "max_sharpe", "min_variance", "risk_parity", "inverse_vol"]
SEEDS = [42, 0, 1, 2, 3]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--universe", default="sector")
    ap.add_argument("--first-year", type=int, default=None)
    ap.add_argument("--n-configs", type=int, default=None,
                    help="count to deflate by, the contrast included; by default "
                         "the total of results/configuration_ledger.json plus "
                         "one. The count of the date of a stored declaration "
                         "reproduces it")
    args = ap.parse_args()

    prices = load(args.universe)
    years = list(range(args.first_year or first_complete_year(prices), 2025))

    series = {}
    for name in BASELINES:
        series[name] = np.concatenate(
            [r.monthly_returns for r in run_years(prices, years, baseline_strategy(name))])
        print(f"  {name} done")
    for seed in SEEDS:
        series[f"vqa{seed}"] = np.concatenate(
            [r.monthly_returns for r in run_years(prices, years, vqa_strategy(seed=seed))])
        print(f"  vqa seed {seed} done")

    reference = series["equal_weight"]
    diffs = {k: v - reference for k, v in series.items() if k != "equal_weight"}

    rho = average_correlation(diffs)
    n_configs = args.n_configs or json.loads(
        (RESULTS_DIR / "configuration_ledger.json").read_text())["total"] + 1
    threshold = critical_z(n_configs, rho, 0.05)

    declaration = {
        "universe": args.universe,
        "years": [years[0], years[-1]],
        "months": int(len(reference)),
        "mean_correlation": rho,
        "configurations": n_configs,
        "independent_equivalent": effective_trials(n_configs, rho),
        "deflated_threshold_z": threshold,
        "undeflated_threshold_z": 1.6449,
        "metric": "Sharpe difference against 1/N, Ledoit-Wolf statistic",
    }
    (RESULTS_DIR / f"threshold_{args.universe}.json").write_text(
        json.dumps(declaration, indent=2, ensure_ascii=False), encoding="utf-8")

    print()
    for key, value in declaration.items():
        print(f"{key:28s} {value}")


if __name__ == "__main__":
    main()
