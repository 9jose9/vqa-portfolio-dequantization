"""Why the alphabetical order wins in the broad universe.

In the small universes the alphabetical order was irrelevant: percentiles 41 and
36 of the permutation distribution. In the broad universe it beats all two
hundred random permutations, percentile 100, p = 0.005. The difference needs
explaining, and there is a testable explanation.

The tickers of the broad universe **encode the asset class in their name**: the
iShares country ETFs all begin with `EW`, the SPDR sector ones with `XL`.
Sorting alphabetically groups them by class without anyone deciding it. And the
readout map selects **contiguous blocks**, so on a grouped order it can bet on
whole classes, whereas on a random order its blocks mix countries with sectors.

If that is what happens, the prediction is sharp:

    deliberately grouped  >=  alphabetical  >  random  >  interleaved

And if it holds, the conclusion is that the performance of the method is
determined by whether the data vendor's naming convention encodes useful
structure. Not the circuit.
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

# Classes of the broad universe, by construction of the ticker.
CLASSES = {
    "country": lambda t: t.startswith("EW") or t == "EZU",
    "broad": lambda t: t in ("IWM", "QQQ", "SPY"),
    "sector": lambda t: t.startswith("XL"),
}


def classify(tickers):
    out = {}
    for t in tickers:
        for name, test in CLASSES.items():
            if test(t):
                out[t] = name
                break
        else:
            out[t] = "other"
    return out


def grouped_order(tickers):
    """Deliberately grouped by class. It should match the alphabetical one."""
    labels = classify(tickers)
    return sorted(tickers, key=lambda t: (labels[t], t))


def interleaved_order(tickers, seed=0):
    """Interleaved: each consecutive position from a different class.

    It is the worst case for a block selector: no contiguous stretch
    corresponds to a class.
    """
    labels = classify(tickers)
    buckets = {}
    for t in tickers:
        buckets.setdefault(labels[t], []).append(t)
    rng = np.random.default_rng(seed)
    for values in buckets.values():
        rng.shuffle(values)

    out, keys = [], sorted(buckets)
    while any(buckets[k] for k in keys):
        for k in keys:
            if buckets[k]:
                out.append(buckets[k].pop())
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--universe", default="broad")
    ap.add_argument("--first-year", type=int, default=2006)
    ap.add_argument("--n-random", type=int, default=40)
    args = ap.parse_args()

    prices = load(args.universe)
    tickers = list(prices.columns)
    years = list(range(args.first_year, 2025))
    labels = classify(tickers)

    print(f"universe {args.universe}: {len(tickers)} assets, {years[0]}-{years[-1]}")
    counts = pd.Series(labels).value_counts().to_dict()
    print(f"classes: {counts}")
    print()
    print(f"alphabetical: {tickers}")
    grouped = grouped_order(tickers)
    inter = interleaved_order(tickers)
    print(f"grouped     : {grouped}")
    print(f"interleaved : {inter}")
    print()

    def evaluate(order, label):
        if label == "equal_weight":
            return summarise(run_years(prices, years, baseline_strategy("equal_weight")),
                             label)
        res = run_years(prices[order], years, vqa_strategy())
        record = summarise(res, label)
        record["order"] = ",".join(order)
        return record

    # The whole plan is built BEFORE evaluating anything, and in a single pass of
    # the generator, so that `random_k` designates the same order whether or
    # not the run is resumed. If the permutations were drawn inside the loop,
    # skipping those already done would shift the generator and the labels would
    # no longer correspond.
    rng = np.random.default_rng(7)
    plan = [(tickers, "alphabetical"), (grouped, "grouped"), (inter, "interleaved")]
    plan += [(list(rng.permutation(tickers)), f"random_{k}")
             for k in range(args.n_random)]
    plan.append((tickers, "equal_weight"))

    # Results are saved AFTER EACH evaluation, as in `run_ansatz_sweep`. There
    # are forty-four backtests of thirty-two assets, a good half hour, and
    # writing only at the end means losing everything on any interruption.
    path = RESULTS_DIR / f"ordering_mechanism_{args.universe}.csv"
    rows, done = [], set()
    if path.exists():
        previous = pd.read_csv(path)
        rows = previous.to_dict("records")
        done = set(previous["strategy"])
        print(f"resuming: {len(done)} of {len(plan)} orders already evaluated")

    for order, label in plan:
        if label in done:
            continue
        rows.append(evaluate(order, label))
        pd.DataFrame(rows).to_csv(path, index=False)

    df = pd.DataFrame(rows)

    fixed = df[df["strategy"].isin(
        ["alphabetical", "grouped", "interleaved", "equal_weight"])]
    rand = df[df["strategy"].str.startswith("random")]

    print(f"{'order':14s} {'return':>9s} {'Sharpe':>9s}")
    for _, r in fixed.iterrows():
        print(f"{r['strategy']:14s} {r['mean_annual_return']*100:9.2f} "
              f"{r['aggregate_sharpe']:9.4f}")
    print(f"{'random':14s} {rand['mean_annual_return'].mean()*100:9.2f} "
          f"{rand['aggregate_sharpe'].mean():9.4f}   "
          f"(sd {rand['aggregate_sharpe'].std(ddof=1):.4f}, n={len(rand)})")

    print()
    order_ok = (
        float(fixed.loc[fixed["strategy"] == "grouped", "aggregate_sharpe"].iloc[0])
        > rand["aggregate_sharpe"].mean()
        > float(fixed.loc[fixed["strategy"] == "interleaved", "aggregate_sharpe"].iloc[0])
    )
    print(f"prediction grouped > random > interleaved: {order_ok}")


if __name__ == "__main__":
    main()
