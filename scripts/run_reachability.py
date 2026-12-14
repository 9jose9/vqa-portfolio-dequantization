"""Reachability table and the reach-versus-conditioning test.

Two outputs, which are the two new claims of the article:

1. `results/reachability_fraction.csv` --- what fraction of the simplex the
   readout reaches, by two independent computation routes.

2. `results/reachability_windows_<universe>.csv` --- window by window, whether
   the optimum of the classical control falls inside the reachable set of the
   circuit and what the training-cost gap is. It is the test that separates
   REACH from CONDITIONING: if the gap also appeared where the optimum is
   reachable, the explanation would be one of optimisation dynamics. It does
   not appear.

Usage:
    python scripts/run_reachability.py --universe sector --windows 40
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import fisher_exact

import pandas as pd  # noqa: F811  (already imported above; explicit for windows)

from vqaudit.ansatz import classical_cosine, paper_closed_form
from vqaudit.baselines import annual_moments
from vqaudit.data import load
from vqaudit.optimise import negative_sharpe
from vqaudit.reach import (feasible_interval, is_reachable, reachable_fraction,
                           reachable_fraction_bruteforce)
from vqaudit.weights import expvals_to_weights
from vqaudit.paths import RESULTS_DIR, quiet_third_party_warnings

quiet_third_party_warnings()

SIZES = [3, 4, 5, 6, 7, 8, 9, 10, 12, 15, 32]


def fractions_table(draws: int, grid_draws: int) -> pd.DataFrame:
    rows = []
    for n in SIZES:
        frac, lo, hi = reachable_fraction(n, draws, seed=0)
        row = {"n": n, "draws": draws, "fraction": frac,
                "ci95_lo": lo, "ci95_hi": hi}
        # The grid route is no use for estimating fractions of order 1e-5: it
        # is used only where there is enough signal, and as a cross-check.
        row["grid_fraction"] = (
            reachable_fraction_bruteforce(n, grid_draws, seed=0, n_grid=60_000)
            if n <= 7 else float("nan"))
        rows.append(row)
        print(f"  n={n:3d}  {frac:.3e}  95% CI [{lo:.2e}, {hi:.2e}]"
              f"  grid {row['grid_fraction']:.3e}", flush=True)
    return pd.DataFrame(rows)


def _best(readout, mu, cov, n, restarts):
    best, weights = np.inf, None
    for s in range(restarts):
        t0 = np.random.default_rng(s).normal(size=n)
        res = minimize(
            lambda t: negative_sharpe(expvals_to_weights(readout(t)), mu, cov),
            t0, method="Nelder-Mead",
            options={"maxiter": 20000, "fatol": 1e-13, "xatol": 1e-11})
        if res.fun < best:
            best, weights = res.fun, expvals_to_weights(readout(res.x))
    return best, weights


def windows(prices, n_windows: int, years: int = 5):
    """SAME construction as `scripts/run_effort_sweep.py`.

    It matters: `load()` returns DAILY prices. Taking `n` consecutive rows gives
    a window of `n` market days, not `n` months, and annualising by 12 instead
    of 252 would be inconsistent with the rest of the article. Here the engine's
    rolling five-year window and `annual_moments` are reused, so that this test
    addresses the same estimation problem as the effort section.
    """
    first = prices.index[0] + pd.DateOffset(years=years)
    dates = pd.date_range(first, prices.index[-1], periods=n_windows)
    output = []
    for end in dates:
        block = prices.loc[end - pd.DateOffset(years=years):end]
        rets = block.pct_change().dropna()
        if len(rets) < 30:
            continue
        mu, cov = annual_moments(rets.to_numpy(), shrink=False)
        output.append((end.strftime("%Y-%m"), mu, cov))
    return output


def windows_table(universe: str, n_windows: int, restarts: int,
                   rescue_restarts: int) -> pd.DataFrame:
    prices = load(universe)
    n = prices.shape[1]

    rows = []
    for k, (label, mu, cov) in enumerate(windows(prices, n_windows)):
        ctrl_cost, weights_ctrl = _best(classical_cosine, mu, cov, n, restarts)
        circ_cost, _ = _best(paper_closed_form, mu, cov, n, restarts)
        lo, hi = feasible_interval(weights_ctrl)
        reachable = is_reachable(weights_ctrl)

        # If the optimum IS reachable but the circuit has not found it, the
        # candidate cause is the search and not the geometry. It is given more
        # restarts BEFORE being counted as an exception, because otherwise an
        # optimiser failure would be read as a reach failure.
        rescued = False
        if reachable and circ_cost - ctrl_cost > 1e-9:
            circ_cost, _ = _best(paper_closed_form, mu, cov, n,
                                   rescue_restarts)
            rescued = True

        rows.append({
            "window": k, "end": label,
            "control_cost": ctrl_cost, "circuit_cost": circ_cost,
            "gap": circ_cost - ctrl_cost,
            "reachable": reachable, "margin": hi - lo,
            "rescued_with_more_restarts": rescued,
        })
        print(f"  window {k:3d}  gap {rows[-1]['gap']:+.6f}"
              f"  reachable {reachable}", flush=True)
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--universe", default="sector")
    ap.add_argument("--windows", type=int, default=40)
    ap.add_argument("--draws", type=int, default=2_000_000)
    ap.add_argument("--grid-draws", type=int, default=2_000)
    ap.add_argument("--restarts", type=int, default=25)
    ap.add_argument("--rescue-restarts", type=int, default=250)
    args = ap.parse_args()

    output = RESULTS_DIR
    output.mkdir(exist_ok=True)

    print("REACHABLE FRACTION OF THE SIMPLEX")
    fr = fractions_table(args.draws, args.grid_draws)
    fr.to_csv(output / "reachability_fraction.csv", index=False)

    print()
    print(f"REACH VERSUS CONDITIONING, universe {args.universe}")
    vt = windows_table(args.universe, args.windows, args.restarts,
                        args.rescue_restarts)
    vt.to_csv(output / f"reachability_windows_{args.universe}.csv", index=False)

    zero = vt["gap"] < 1e-9
    table = [[int((vt.reachable & zero).sum()), int((vt.reachable & ~zero).sum())],
             [int((~vt.reachable & zero).sum()), int((~vt.reachable & ~zero).sum())]]
    print()
    print("                  gap=0     gap>0")
    print(f"  reachable       {table[0][0]:>6d}    {table[0][1]:>6d}")
    print(f"  not reachable   {table[1][0]:>6d}    {table[1][1]:>6d}")
    print(f"  Fisher exact (two-sided): p = {fisher_exact(table)[1]:.3e}")
    print(f"  windows rescued with {args.rescue_restarts} restarts: "
          f"{int(vt.rescued_with_more_restarts.sum())}")


if __name__ == "__main__":
    main()
