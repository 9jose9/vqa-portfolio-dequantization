"""Hardware noise, measured on the backtest and not only on random draws.

`vqaudit/noise.py` derives that a depolarising channel contracts `<Z>` by a
uniform factor, and that the weight map turns that contraction into a shift
towards 1/N. `tests/test_noise.py` checks it on random draws of theta and
against the density-matrix simulator, so the analytical part is closed.

What had not been measured is the consequence that matters to a reader: **what
happens to the out-of-sample result**. On random draws there is no optimiser
and no data; here the optimiser sees the noisy readout and operates on real
windows, which is the situation of an experiment on hardware.

The prediction, declared before running:

  (a) the fraction of the way towards 1/N grows monotonically with `p` and
      tends to one;
  (b) the Sharpe ratio converges to that of the equal-weight portfolio, from
      above or below;
  (c) the turnover falls towards zero, because a portfolio tending to 1/N stops
      moving between rebalances.

The consequence to be put on record is (b) read the other way round: on noisy
hardware the method **degrades not towards chance but towards a reasonable
portfolio**, so an acceptable result on hardware is compatible with the circuit
having stopped contributing anything. It is the trap the module announces,
quantified here.
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from vqaudit.backtest import run_years, summarise
from vqaudit.data import first_complete_year, load
from vqaudit.noise import contracted_closed_form, depolarising_contraction
from vqaudit.strategies import baseline_strategy, vqa_strategy
from vqaudit.weights import equal_weight_fraction
from vqaudit.paths import RESULTS_DIR, quiet_third_party_warnings

quiet_third_party_warnings()

# Depolarisation levels per rotation. The upper end is not meant to be
# realistic: it is there to see the full convergence, which is what makes the
# prediction falsifiable. The low levels (0.005 to 0.02) are the order of
# magnitude of the single-qubit gate infidelity on current superconducting
# hardware.
LEVELS = [0.0, 0.005, 0.01, 0.02, 0.05, 0.10, 0.20, 0.40]


def noisy_readout_closed(p: float):
    """One-layer readout with the noise already incorporated in closed form.

    The contracted closed form is used rather than `noisy_readout`, which
    simulates the density matrix: `tests/test_noise.py` shows that they agree to
    1e-10, and the closed form costs the same as the clean one. Simulating the
    density matrix at every Adam step of every month over twenty-one years
    would not yield a different figure.
    """
    return lambda theta: contracted_closed_form(theta, p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--universe", default="sector")
    ap.add_argument("--levels", nargs="+", type=float, default=LEVELS)
    ap.add_argument("--first-year", type=int, default=None)
    ap.add_argument("--last-year", type=int, default=2024)
    args = ap.parse_args()

    prices = load(args.universe)
    first = args.first_year or first_complete_year(prices)
    years = list(range(first, args.last_year + 1))

    print(f"universe {args.universe}: {prices.shape[1]} assets, "
          f"years {years[0]}-{years[-1]}")
    print("the optimiser sees the noisy readout, as on hardware")
    print()

    rows = []
    for p in args.levels:
        res = run_years(prices, years, vqa_strategy(readout=noisy_readout_closed(p)))
        record = summarise(res, f"vqa_p{p:g}")
        record["p"] = p
        record["contraction"] = depolarising_contraction(p)
        record["equal_weight_share"] = float(
            np.mean([equal_weight_fraction(w) for r in res for w in r.weights.values()])
        )
        rows.append(record)
        print(f"  p = {p:<6g} contraction {record['contraction']:.4f}  "
              f"fraction towards 1/N {record['equal_weight_share']:.4f}  "
              f"Sharpe {record['aggregate_sharpe']:.4f}")

    res = run_years(prices, years, baseline_strategy("equal_weight"))
    reference = summarise(res, "equal_weight")
    reference["p"] = np.nan
    reference["contraction"] = np.nan
    reference["equal_weight_share"] = 1.0
    rows.append(reference)

    df = pd.DataFrame(rows)
    df.to_csv(RESULTS_DIR / f"noise_sweep_{args.universe}.csv", index=False)

    print()
    print(df[["strategy", "mean_annual_return", "aggregate_sharpe",
              "mean_turnover", "equal_weight_share"]].to_string(
        index=False, float_format=lambda v: f"{v:9.4f}"))

    sweep = df[df["p"].notna()].sort_values("p")
    frac = sweep["equal_weight_share"].to_numpy()
    sharpe = sweep["aggregate_sharpe"].to_numpy()
    turnover = sweep["mean_turnover"].to_numpy()
    sharpe_1n = float(reference["aggregate_sharpe"])

    print()
    print("(a) the portfolio approaches 1/N as the noise grows")
    print(f"    fraction : {' -> '.join(f'{v:.3f}' for v in frac)}")
    print(f"    monotonically increasing: {bool(np.all(np.diff(frac) >= -1e-9))}")
    print()
    print("(b) and its Sharpe converges to that of the equal-weight portfolio")
    gap = np.abs(sharpe - sharpe_1n)
    print(f"    Sharpe   : {' -> '.join(f'{v:.3f}' for v in sharpe)}")
    print(f"    1/N is   : {sharpe_1n:.4f}")
    print(f"    distance : {' -> '.join(f'{v:.3f}' for v in gap)}")
    print(f"    the final distance is smaller than the initial one: {bool(gap[-1] < gap[0])}")
    print()
    print("(c) and the turnover falls towards zero")
    print(f"    turnover : {' -> '.join(f'{v:.3f}' for v in turnover)}")
    print(f"    monotonically decreasing: {bool(np.all(np.diff(turnover) <= 1e-9))}")

    # The point to be put on record, with numbers rather than adjectives.
    print()
    realistic = sweep[sweep["p"].between(0.005, 0.02)]
    if len(realistic):
        print("At current hardware noise levels (p from 0.005 to 0.02):")
        for _, r in realistic.iterrows():
            print(f"    p = {r['p']:<6g} Sharpe {r['aggregate_sharpe']:.4f} "
                  f"against {sharpe_1n:.4f} for 1/N, "
                  f"fraction towards 1/N {r['equal_weight_share']:.4f}")


if __name__ == "__main__":
    main()
