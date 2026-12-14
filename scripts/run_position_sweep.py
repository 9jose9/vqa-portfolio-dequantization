"""The positional clue left by the ordering-mechanism test, with its own sweep.

The mechanism test left the following: `alphabetical` and `grouped` are equally
grouped by class (three contiguous blocks each) and yet differ by 0.088 in
Sharpe. The only thing separating them is where the IWM/QQQ/SPY block falls: at
positions 20-22 or at 0-2. With those three tickers removed, the two sequences
are identical.

That is an observation drawn from two points and no more than that. For it to be a mechanism the sweep is needed: move the position of the
block along the chain and see whether the Sharpe ratio follows it.

There are two possible outcomes and both say something:

  - If the Sharpe varies systematically with position, the mechanism is
    positional and is identified: what decides the result is where the readout
    map places the assets that matter, not whether it groups by class.
  - If it varies erratically, then there is not even a mechanism: the 0.088
    difference between alphabetical and grouped is one more realisation of the
    same arbitrariness already measured by the permutation distribution, and
    section 14 closes by saying so.

Neither rescues the class-grouping hypothesis, which is already falsified.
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

BLOCK = ["IWM", "QQQ", "SPY"]


def order_with_block_at(tickers: list[str], position: int) -> list[str]:
    """The alphabetical order with the block moved to `position`.

    The rest keeps its relative alphabetical order, so the position of the
    block is the ONLY thing that changes between configurations. It is the same
    condition that made the alphabetical/grouped test clean, applied to the
    whole chain.
    """
    rest = [t for t in tickers if t not in BLOCK]
    return rest[:position] + BLOCK + rest[position:]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--universe", default="broad")
    ap.add_argument("--first-year", type=int, default=2006)
    ap.add_argument("--step", type=int, default=3)
    args = ap.parse_args()

    prices = load(args.universe)
    tickers = list(prices.columns)
    years = list(range(args.first_year, 2025))
    n_rest = len(tickers) - len(BLOCK)

    positions = list(range(0, n_rest + 1, args.step))
    if n_rest not in positions:
        positions.append(n_rest)

    alphabetical_position = [t for t in tickers if t not in BLOCK].index("EZU") + 1
    print(f"universe {args.universe}: {len(tickers)} assets, "
          f"{years[0]}-{years[-1]}")
    print(f"block {BLOCK} sweeping {len(positions)} positions from 0 to {n_rest}")
    print(f"the alphabetical order places it at position {alphabetical_position}")
    print()

    path = RESULTS_DIR / f"position_sweep_{args.universe}.csv"
    rows, done = [], set()
    if path.exists():
        previous = pd.read_csv(path)
        rows = previous.to_dict("records")
        done = set(previous["strategy"])
        print(f"resuming: {len(done)} positions already evaluated")

    for position in positions:
        label = f"pos{position:02d}"
        if label in done:
            continue
        order = order_with_block_at(tickers, position)
        record = summarise(run_years(prices[order], years, vqa_strategy()), label)
        record["position"] = position
        record["order"] = ",".join(order)
        rows.append(record)
        pd.DataFrame(rows).to_csv(path, index=False)
        print(f"  position {position:2d}  Sharpe {record['aggregate_sharpe']:.4f}  "
              f"return {record['mean_annual_return']*100:5.2f}%")

    if "equal_weight" not in done:
        record = summarise(run_years(prices, years,
                                     baseline_strategy("equal_weight")),
                           "equal_weight")
        record["position"] = np.nan
        record["order"] = ""
        rows.append(record)
        pd.DataFrame(rows).to_csv(path, index=False)

    df = pd.DataFrame(rows)
    sweep = df[df["position"].notna()].sort_values("position")
    sharpe = sweep["aggregate_sharpe"].to_numpy()
    pos = sweep["position"].to_numpy()

    print()
    print(sweep[["position", "mean_annual_return", "aggregate_sharpe",
                 "mean_turnover"]].to_string(
        index=False, float_format=lambda v: f"{v:9.4f}"))

    # Rank correlation: measures systematic trend without assuming it is linear.
    from scipy import stats
    rho, p_rho = stats.spearmanr(pos, sharpe)

    print()
    print("IS THERE A TREND WITH POSITION?")
    print(f"  range of the Sharpe over the positions : {sharpe.max() - sharpe.min():.4f}")
    print(f"  standard deviation across positions    : {sharpe.std(ddof=1):.4f}")
    print(f"  Spearman correlation position-Sharpe   : {rho:+.4f} (p = {p_rho:.4f})")
    print(f"  best position  : {int(pos[sharpe.argmax()]):2d} "
          f"with {sharpe.max():.4f}")
    print(f"  worst position : {int(pos[sharpe.argmin()]):2d} "
          f"with {sharpe.min():.4f}")
    print(f"  alphabetical   : position {alphabetical_position}")
    print()
    if p_rho < 0.05:
        print("  Systematic trend: the mechanism IS positional.")
    else:
        print("  No systematic trend: the difference between alphabetical and")
        print("  grouped is one more realisation of the arbitrariness of the order,")
        print("  not an identifiable positional mechanism.")


if __name__ == "__main__":
    main()
