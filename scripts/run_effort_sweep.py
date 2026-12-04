"""Stage 1: how far the circuit can be pushed, and its control with equal treatment.

Pre-specified in `ANALYSIS_PLAN.md`, in the effort-sweep pre-specification
section. It tests P1, trainability.

There is **no backtest** here. Only the **training cost** reached by each
configuration is measured, over twelve fixed windows of the sector universe.
That suffices to answer the open question: with the best conditions for each,
how well does the circuit fit relative to its matched classical control.

And it suffices for a reason worth bearing in mind: if the circuit **does not
even fit the objective better** than a control with the same parameters and the
same compute, then there is no trainability advantage to discuss, and the only
avenue left would be an inductive bias that helps out of sample without helping
in sample. That possibility is tested in stage 2, which is already declared.
"""
from __future__ import annotations

import argparse
import itertools
import warnings

from pathlib import Path

import numpy as np
import pandas as pd

from vqaudit.ansatz import classical_cosine, classical_tanh, paper_closed_form
from vqaudit.baselines import annual_moments
from vqaudit.data import load
from vqaudit.optimisers import optimise_with

warnings.filterwarnings("ignore")

ARMS = {
    "vqc_L1_chain": paper_closed_form,
    "control_coseno": classical_cosine,
    "control_tanh": classical_tanh,
}

# (optimiser, step size). Nelder-Mead uses no step size.
METHODS = [("adam", 0.003), ("adam", 0.01), ("adam", 0.03), ("adam", 0.1),
           ("spsa", 0.05), ("spsa", 0.2), ("nelder_mead", np.nan)]
BUDGETS = [200, 2000, 20000]
INITS = ["randn", "small", "uniform"]
RESTARTS = [1, 8]


def windows(prices, n_windows: int, window_years: int = 5):
    """Training windows spread over the whole period.

    They are taken equally spaced and not at random so that the set is the same
    in any rerun and no further seed has to be declared.
    """
    first = prices.index[0] + pd.DateOffset(years=window_years)
    last = prices.index[-1]
    dates = pd.date_range(first, last, periods=n_windows)
    out = []
    for end in dates:
        block = prices.loc[end - pd.DateOffset(years=window_years):end]
        rets = block.pct_change().dropna()
        if len(rets) < 30:
            continue
        mu, cov = annual_moments(rets.to_numpy(), shrink=False)
        out.append((end.strftime("%Y-%m"), mu, cov))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--universe", default="sectores")
    ap.add_argument("--n-windows", type=int, default=12)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    prices = load(args.universe)
    n = prices.shape[1]
    wins = windows(prices, args.n_windows)

    grid = list(itertools.product(ARMS, METHODS, BUDGETS, INITS, RESTARTS))
    print(f"universe {args.universe}: {n} assets, {len(wins)} windows")
    print(f"grid: {len(grid)} configurations x {len(wins)} windows = "
          f"{len(grid) * len(wins)} optimisations")
    print("budget in EVALUATIONS; the hundred steps of the article are "
          f"{1 + 100 * (2 * n + 1)}")
    print()

    path = Path(f"results/effort_sweep_{args.universe}.csv")
    rows, done = [], set()
    if path.exists():
        previous = pd.read_csv(path)
        rows = previous.to_dict("records")
        done = set(previous["clave"])
        print(f"resuming: {len(done)} configurations already done")

    for i, (arm, (method, step), budget, init, restarts) in enumerate(grid):
        key = f"{arm}|{method}|{step}|{budget}|{init}|{restarts}"
        if key in done:
            continue
        costs, evals = [], []
        for label, mu, cov in wins:
            out = optimise_with(ARMS[arm], n, mu, cov, optimiser=method,
                                budget_evals=budget,
                                stepsize=0.01 if np.isnan(step) else step,
                                init=init, restarts=restarts, seed=args.seed)
            costs.append(float(out.cost_history.min()))
            evals.append(out.n_evaluations)
        rows.append({
            "clave": key, "brazo": arm, "optimizador": method, "paso": step,
            "presupuesto": budget, "inicializacion": init, "reinicios": restarts,
            "coste_medio": float(np.mean(costs)),
            "coste_sd": float(np.std(costs, ddof=1)),
            "evaluaciones_medias": float(np.mean(evals)),
        })
        pd.DataFrame(rows).to_csv(path, index=False)
        if (i + 1) % 20 == 0:
            print(f"  {len(rows)}/{len(grid)}")

    analyse(pd.DataFrame(rows))


def analyse(df: pd.DataFrame):
    print()
    print("BEST CONFIGURATION OF EACH ARM, by mean training cost")
    print("(the cost is -Sharpe in the window, so LOWER is better)")
    print()
    best = {}
    for arm, block in df.groupby("brazo"):
        row = block.loc[block["coste_medio"].idxmin()]
        best[arm] = row
        print(f"{arm:16s} cost {row['coste_medio']:+.4f}  "
              f"{row['optimizador']}/{row['paso']}  "
              f"budget {int(row['presupuesto'])}  "
              f"init {row['inicializacion']}  restarts {int(row['reinicios'])}")

    circuit = best.get("vqc_L1_chain")
    controls = [best[a] for a in best if a.startswith("control")]
    if circuit is None or not controls:
        return
    best_control = min(controls, key=lambda r: r["coste_medio"])

    print()
    print("TEST OF P1 (trainability)")
    delta = float(circuit["coste_medio"] - best_control["coste_medio"])
    print(f"  best circuit   : {circuit['coste_medio']:+.6f}")
    print(f"  best control   : {best_control['coste_medio']:+.6f} "
          f"({best_control['brazo']})")
    print(f"  difference     : {delta:+.6f}  "
          f"({'the circuit fits BETTER' if delta < 0 else 'the control fits better or equally'})")
    print()
    print(f"  P1 holds (the circuit does NOT train better): {delta >= 0}")

    print()
    print("Where the improvement comes from, if any: cost of the arm by optimiser")
    pivot = df.pivot_table(index="optimizador", columns="brazo",
                           values="coste_medio", aggfunc="min")
    print(pivot.to_string(float_format=lambda v: f"{v:+.4f}"))

    print()
    print("And the effect of the warm start at 1/N, all else equal")
    warm = df.pivot_table(index="inicializacion", columns="brazo",
                          values="coste_medio", aggfunc="min")
    print(warm.to_string(float_format=lambda v: f"{v:+.4f}"))


if __name__ == "__main__":
    main()
