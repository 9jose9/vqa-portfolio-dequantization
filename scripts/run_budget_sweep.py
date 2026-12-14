"""The falsifiable prediction: a larger budget destroys the advantage.

If the VQA portfolio resembles 1/N because the optimiser stops before reaching
the optimum, then increasing the budget must (a) move the solution away from
the equal-weight portfolio, (b) bring it closer to the Markowitz optimum, and
(c) worsen its out-of-sample result, because that optimum overfits mu and Sigma.

The three together are a risky prediction. If the VQA kept its advantage when
optimising better, the under-optimisation explanation would be refuted and
another would have to be sought. That is why it is run.
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from vqaudit.backtest import run_years, summarise
from vqaudit.data import load
from vqaudit.strategies import baseline_strategy, vqa_strategy
from vqaudit.weights import equal_weight_fraction
from vqaudit.paths import RESULTS_DIR, quiet_third_party_warnings

quiet_third_party_warnings()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--universe", default="u15")
    ap.add_argument("--budgets", nargs="+", type=int, default=[0, 25, 100, 400, 1600])
    ap.add_argument("--first-year", type=int, default=2016)
    ap.add_argument("--last-year", type=int, default=2024)
    args = ap.parse_args()

    prices = load(args.universe)
    years = list(range(args.first_year, args.last_year + 1))
    print(f"universe {args.universe}, years {years[0]}-{years[-1]}")
    print("budget 100 is that of the audited study")
    print()

    rows = []
    for budget in args.budgets:
        res = run_years(prices, years, vqa_strategy(budget=budget))
        record = summarise(res, f"vqa_budget{budget}")
        record["budget"] = budget
        record["equal_weight_share"] = float(
            np.mean([equal_weight_fraction(w) for r in res for w in r.weights.values()])
        )
        rows.append(record)
        print(f"  budget {budget:5d} done")

    for name in ("equal_weight", "max_sharpe"):
        res = run_years(prices, years, baseline_strategy(name))
        record = summarise(res, name)
        record["budget"] = np.nan
        record["equal_weight_share"] = float(
            np.mean([equal_weight_fraction(w) for r in res for w in r.weights.values()])
        )
        rows.append(record)

    df = pd.DataFrame(rows)
    df.to_csv(RESULTS_DIR / f"budget_sweep_{args.universe}.csv", index=False)
    print()
    print(
        df[["strategy", "mean_annual_return", "aggregate_sharpe",
            "mean_turnover", "equal_weight_share"]].to_string(
            index=False, float_format=lambda v: f"{v:9.4f}")
    )

    sweep = df[df["budget"].notna()].sort_values("budget")
    budgets = list(sweep["budget"])
    frac = sweep["equal_weight_share"].to_numpy()
    sharpe = sweep["aggregate_sharpe"].to_numpy()

    print()
    print("(a) as the budget increases the portfolio moves away from 1/N")
    print(f"    equal-weight fraction : {' -> '.join(f'{v:.3f}' for v in frac)}")
    print(f"    monotonically decreasing: {bool(np.all(np.diff(frac) <= 1e-9))}")
    print()
    print("(c) and its out-of-sample result worsens")
    print(f"    Aggregate Sharpe: {' -> '.join(f'{v:.3f}' for v in sharpe)}")
    if 100.0 in budgets:
        idx = budgets.index(100.0)
        print(f"    the largest budget falls below that of the article: "
              f"{bool(sharpe[-1] < sharpe[idx])}")


if __name__ == "__main__":
    main()
