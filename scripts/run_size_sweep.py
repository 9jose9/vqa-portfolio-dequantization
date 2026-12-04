"""How the result depends on the SIZE of the universe, with everything else fixed.

Pre-specified in `ANALYSIS_PLAN.md`, in the size-sweep pre-specification
section. Predictions P1, P2 and P3 are declared there before this is executed,
and all three are tested at the end, however they turn out.

What the project has otherwise is not a size test: it is five universes that
differ in size *and* in period, asset class and survivorship bias. Here only
`n` changes. Nested subsets of the broad universe (each draw samples a
permutation of the thirty-two tickers and takes the first `n`, so that the
size-8 subset is contained in the size-12 one), and within each subset the
assets are listed in alphabetical order, which is the vendor's convention, so
as not to confound size with order.
"""
from __future__ import annotations

import argparse
import warnings

from pathlib import Path

import numpy as np
import pandas as pd

from vqaudit.backtest import run_years, summarise
from vqaudit.data import load
from vqaudit.strategies import baseline_strategy, vqa_strategy
from vqaudit.weights import equal_weight_fraction

warnings.filterwarnings("ignore")

SIZES = [4, 8, 12, 16, 20, 24, 28, 32]
SEEDS = [42, 0, 1, 2, 3]          # one per draw, from the declared list
BASELINES = ["equal_weight", "max_sharpe", "min_variance", "risk_parity",
             "inverse_vol"]


def nested_subsets(tickers: list[str], sizes: list[int], seed: int):
    """Nested subsets: the one of size `n` contains the one of size `n-1`.

    Nesting matters. With independent subsets per size, the difference between
    `n` and `n+4` would mix the effect of size with that of having drawn other
    assets; with nesting, the only thing that changes between consecutive
    sizes is the assets that are added.
    """
    order = list(np.random.default_rng(seed).permutation(tickers))
    return {n: sorted(order[:n]) for n in sizes}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--universe", default="amplio")
    ap.add_argument("--first-year", type=int, default=2006)
    ap.add_argument("--sizes", nargs="+", type=int, default=SIZES)
    ap.add_argument("--draws", type=int, default=5)
    args = ap.parse_args()

    prices = load(args.universe)
    tickers = list(prices.columns)
    years = list(range(args.first_year, 2025))

    print(f"base universe {args.universe}: {len(tickers)} assets, "
          f"{years[0]}-{years[-1]}")
    print(f"sizes {args.sizes}, {args.draws} nested draws per size")
    print("declared prediction: P1 fraction towards 1/N GROWS with n; "
          "P2 VQA advantage DECREASES with n; P3 never exceeds 0.120")
    print()

    path = Path(f"results/size_sweep_{args.universe}.csv")
    rows, done = [], set()
    if path.exists():
        previous = pd.read_csv(path)
        rows = previous.to_dict("records")
        done = set(previous["clave"])
        print(f"resuming: {len(done)} runs already done")

    plan = []
    for draw in range(args.draws):
        subsets = nested_subsets(tickers, args.sizes, seed=draw)
        seed = SEEDS[draw % len(SEEDS)]
        for n in args.sizes:
            plan.append((draw, n, subsets[n], seed))

    total = len(plan) * (1 + len(BASELINES))
    for draw, n, subset, seed in plan:
        window = prices[subset]
        for arm in ["vqa", *BASELINES]:
            key = f"d{draw}_n{n}_{arm}"
            if key in done:
                continue
            fn = (vqa_strategy(seed=seed) if arm == "vqa"
                  else baseline_strategy(arm))
            res = run_years(window, years, fn)
            record = summarise(res, arm)
            record.update({
                "clave": key, "extraccion": draw, "n": n, "brazo": arm,
                "semilla_vqa": seed if arm == "vqa" else np.nan,
                "fraccion_equiponderada": float(np.mean(
                    [equal_weight_fraction(w) for r in res
                     for w in r.weights.values()])),
                "activos": ",".join(subset),
            })
            rows.append(record)
            pd.DataFrame(rows).to_csv(path, index=False)
        print(f"  draw {draw} n={n:2d} (seed {seed}) done "
              f"[{len(rows)}/{total}]")

    analyse(pd.DataFrame(rows), args.sizes)


def analyse(df: pd.DataFrame, sizes: list[int]):
    from scipy import stats

    vqa = df[df["brazo"] == "vqa"]
    classical = df[df["brazo"] != "equal_weight"]
    classical = classical[classical["brazo"] != "vqa"]

    print()
    print(f"{'n':>3s} {'fraction 1/N':>13s} {'Sharpe VQA':>11s} "
          f"{'best classical':>14s} {'1/N':>8s} {'VQA-classical':>12s}")
    summary = []
    for n in sizes:
        f = vqa[vqa["n"] == n]["fraccion_equiponderada"].mean()
        sv = vqa[vqa["n"] == n]["sharpe_agregado"].mean()
        # The best classical arm is chosen WITHIN each draw and then averaged;
        # choosing it on the mean would artificially favour the VQA.
        best, eq = [], []
        for draw in df["extraccion"].unique():
            block = classical[(classical["n"] == n) & (classical["extraccion"] == draw)]
            if len(block):
                best.append(block["sharpe_agregado"].max())
            e = df[(df["n"] == n) & (df["extraccion"] == draw)
                   & (df["brazo"] == "equal_weight")]
            if len(e):
                eq.append(float(e["sharpe_agregado"].iloc[0]))
        sc, se = float(np.mean(best)), float(np.mean(eq))
        summary.append({"n": n, "fraccion": f, "vqa": sv, "clasico": sc,
                        "eq": se, "ventaja": sv - sc})
        print(f"{n:3d} {f:13.4f} {sv:11.4f} {sc:14.4f} {se:8.4f} {sv - sc:+12.4f}")

    s = pd.DataFrame(summary)
    rho_f, p_f = stats.spearmanr(s["n"], s["fraccion"])
    rho_v, p_v = stats.spearmanr(s["n"], s["ventaja"])

    print()
    print("TEST OF THE DECLARED PREDICTIONS")
    print(f"  P1  fraction towards 1/N grows with n : Spearman {rho_f:+.4f} "
          f"(p = {p_f:.4f})  -> {'HOLDS' if rho_f > 0 and p_f < 0.05 else 'no'}")
    print(f"  P2  VQA advantage decreases with n    : Spearman {rho_v:+.4f} "
          f"(p = {p_v:.4f})  -> {'HOLDS' if rho_v < 0 and p_v < 0.05 else 'no'}")
    peor = float(s["ventaja"].max())
    print(f"  P3  advantage never exceeds 0.120     : maximum {peor:+.4f}  "
          f"-> {'HOLDS' if peor < 0.120 else 'DOES NOT HOLD'}")
    print()
    print(f"  sizes where the VQA beats the best classical: "
          f"{int((s['ventaja'] > 0).sum())} of {len(s)}")
    print(f"  sizes where the VQA beats 1/N               : "
          f"{int((s['vqa'] > s['eq']).sum())} of {len(s)}")


if __name__ == "__main__":
    main()
