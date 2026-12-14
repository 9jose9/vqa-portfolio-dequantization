"""Does escaping the closed form help?

The predictable objection to the analytical result is that the identity
<Z_k> = prod cos holds for the one-layer ansatz of the article, and that a
deeper circuit or one with another entanglement topology does not satisfy it.
That is true. The question is whether failing to satisfy it buys anything.

Layers and entanglers are swept by simulating the actual circuit, and compared
against two classical controls with the same optimiser, the same budget and
the same number of parameters. If no circuit beats the controls, depth buys
nothing, and the general argument (that the output is n numbers on the
simplex) is supported empirically as well as structurally.
"""
from __future__ import annotations

import argparse


import pandas as pd

from vqaudit.ansatz import classical_cosine, classical_tanh
from vqaudit.backtest import run_years, summarise
from vqaudit.data import load
from vqaudit.strategies import (baseline_strategy, fast_layered_vqa_strategy,
                                vqa_strategy)
from vqaudit.paths import RESULTS_DIR, quiet_third_party_warnings

quiet_third_party_warnings()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--universe", default="u10")
    ap.add_argument("--layers", nargs="+", type=int, default=[1, 2, 3])
    ap.add_argument("--entanglers", nargs="+", default=["chain", "ring", "none"])
    ap.add_argument("--first-year", type=int, default=2019)
    ap.add_argument("--last-year", type=int, default=2024)
    args = ap.parse_args()

    prices = load(args.universe)
    years = list(range(args.first_year, args.last_year + 1))
    print(f"universe {args.universe} ({prices.shape[1]} assets), years {years[0]}-{years[-1]}")
    print("the circuits are simulated; the controls share optimiser and budget")
    print()

    arms = {}
    for layers in args.layers:
        for entangler in args.entanglers:
            arms[f"vqc_L{layers}_{entangler}"] = fast_layered_vqa_strategy(layers, entangler)
    arms["control_cosine"] = vqa_strategy(readout=classical_cosine)
    arms["control_tanh"] = vqa_strategy(readout=classical_tanh)
    arms["equal_weight"] = baseline_strategy("equal_weight")
    arms["max_sharpe"] = baseline_strategy("max_sharpe")

    # Results are saved AFTER EACH configuration, not at the end. Simulating
    # circuits costs on the order of an hour per configuration, and a version
    # that only wrote on completion would force all the work done to be
    # discarded if the run had to be interrupted.
    path = RESULTS_DIR / f"ansatz_sweep_{args.universe}.csv"
    done = set()
    rows = []
    if path.exists():
        previous = pd.read_csv(path)
        rows = previous.to_dict("records")
        done = set(previous["strategy"])
        print(f"  resuming: {len(done)} configurations already done")

    for name, fn in arms.items():
        if name in done:
            continue
        rows.append(summarise(run_years(prices, years, fn), name))
        pd.DataFrame(rows).to_csv(path, index=False)
        print(f"  {name:22s} done and saved")

    df = pd.DataFrame(rows).sort_values("aggregate_sharpe", ascending=False)
    print()
    print(
        df[["strategy", "mean_annual_return", "aggregate_sharpe",
            "mean_turnover"]].to_string(index=False,
                                         float_format=lambda v: f"{v:9.4f}")
    )

    def pick(prefix):
        return df[df["strategy"].str.startswith(prefix)]["aggregate_sharpe"].max()
    print()
    print(f"best circuit           : {pick('vqc'):.4f}")
    print(f"best classical control : {pick('control'):.4f}")
    print(f"equal weight           : {pick('equal_weight'):.4f}")


if __name__ == "__main__":
    main()
