"""Stage 2: to the backtest, with the best configuration of each arm.

Declared in `ANALYSIS_PLAN.md` before running stage 1, so that it would not be
a later addition. It tests P2 and P3.

The configuration of each arm is **read from the stage-1 CSV** and chosen by
**mean training cost**, never by out-of-sample result. It is read rather than
typed by hand so that there is no way to transcribe the convenient one.

Why it is still worth doing even though P1 is already settled: the circuit
fits the training objective WORSE than its controls. That does not close the
question, it shifts it. Fitting worse in sample is exactly what H2 proposed as
a regularisation mechanism, so an arm that trains worse could still perform
better out of sample. It is the last avenue left to the advantage and it has to
be measured.
"""
from __future__ import annotations

import argparse
import warnings

from pathlib import Path

import numpy as np
import pandas as pd

from vqaudit.ansatz import classical_cosine, classical_tanh, paper_closed_form
from vqaudit.backtest import run_years, summarise
from vqaudit.baselines import annual_moments
from vqaudit.data import first_complete_year, load
from vqaudit.optimisers import optimise_with
from vqaudit.sharpe_test import sharpe_difference_test
from vqaudit.stats import holm_bonferroni
from vqaudit.strategies import baseline_strategy
from vqaudit.weights import equal_weight_fraction

warnings.filterwarnings("ignore")

READOUTS = {
    "vqc_L1_chain": paper_closed_form,
    "control_coseno": classical_cosine,
    "control_tanh": classical_tanh,
}


def tuned_strategy(readout, config: dict, seed: int = 42):
    """Arm with the configuration chosen in stage 1."""
    def strategy(window):
        n = window.shape[1]
        rets = window.pct_change().dropna()
        if len(rets) < 30:
            return np.ones(n) / n, True
        mu, cov = annual_moments(rets.to_numpy(), shrink=False)
        out = optimise_with(
            readout, n, mu, cov,
            optimiser=config["optimizador"],
            budget_evals=int(config["presupuesto"]),
            stepsize=0.01 if pd.isna(config["paso"]) else float(config["paso"]),
            init=config["inicializacion"],
            restarts=int(config["reinicios"]),
            seed=seed,
        )
        return out.weights, False
    return strategy


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--universe", default="sectores")
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 0, 1])
    args = ap.parse_args()

    sweep = pd.read_csv(f"results/effort_sweep_{args.universe}.csv")
    prices = load(args.universe)
    years = list(range(first_complete_year(prices), 2025))

    chosen = {}
    print("CONFIGURATION CHOSEN BY TRAINING COST (not by result)")
    for arm in READOUTS:
        block = sweep[sweep["brazo"] == arm]
        row = block.loc[block["coste_medio"].idxmin()].to_dict()
        chosen[arm] = row
        print(f"  {arm:16s} cost {row['coste_medio']:+.4f}  "
              f"{row['optimizador']}/{row['paso']}  "
              f"budget {int(row['presupuesto'])}  init {row['inicializacion']}  "
              f"restarts {int(row['reinicios'])}")
    print()

    path = Path(f"results/effort_stage2_{args.universe}.csv")
    rows, series, done = [], {}, set()
    npz = Path(f"results/effort_stage2_series_{args.universe}.npz")
    if path.exists() and npz.exists():
        rows = pd.read_csv(path).to_dict("records")
        series = {k: v for k, v in np.load(npz).items()}
        done = set(series)
        print(f"resuming: {len(done)} runs done")

    plan = [(arm, s) for arm in READOUTS for s in args.seeds]
    plan.append(("equal_weight", -1))
    for arm, seed in plan:
        key = f"{arm}_s{seed}" if seed >= 0 else arm
        if key in done:
            continue
        fn = (baseline_strategy("equal_weight") if arm == "equal_weight"
              else tuned_strategy(READOUTS[arm], chosen[arm], seed))
        res = run_years(prices, years, fn)
        record = summarise(res, key)
        record["brazo"], record["semilla"] = arm, seed
        record["fraccion_equiponderada"] = float(np.mean(
            [equal_weight_fraction(w) for r in res for w in r.weights.values()]))
        rows.append(record)
        series[key] = np.concatenate([r.monthly_returns for r in res])
        pd.DataFrame(rows).to_csv(path, index=False)
        np.savez(npz, **series)
        print(f"  {key:24s} Sharpe {record['sharpe_agregado']:.4f}  "
              f"fraction 1/N {record['fraccion_equiponderada']:.4f}")

    df = pd.DataFrame(rows)
    reference = series["equal_weight"]
    eq = float(df[df["brazo"] == "equal_weight"]["sharpe_agregado"].iloc[0])

    print()
    print(f"{'arm':16s} {'mean Sharpe':>13s} {'sd':>8s} {'vs 1/N':>9s}")
    for arm in READOUTS:
        block = df[df["brazo"] == arm]["sharpe_agregado"]
        print(f"{arm:16s} {block.mean():13.4f} {block.std(ddof=1):8.4f} "
              f"{block.mean() - eq:+9.4f}")
    print(f"{'equal_weight':16s} {eq:13.4f}")

    print()
    print("TEST P2: the tuned circuit against its tuned controls")
    pvals, detail = {}, {}
    for control in ("control_coseno", "control_tanh"):
        for s in args.seeds:
            a, b = series[f"vqc_L1_chain_s{s}"], series[f"{control}_s{s}"]
            lw = sharpe_difference_test(a, b, n_boot=2000, block=6)
            pvals[f"{control}_s{s}"] = lw["p_bootstrap"]
            detail[f"{control}_s{s}"] = lw
    corrected = holm_bonferroni(pvals)
    wins = 0
    for name in sorted(corrected, key=lambda k: corrected[k]["p"]):
        lw, c = detail[name], corrected[name]
        ok = lw["diferencia"] > 0 and c["rechaza"]
        wins += int(ok)
        print(f"  {name:22s} diff {lw['diferencia']:+.4f}  z {lw['estadistico']:+6.3f}"
              f"  p {c['p']:.4f}  Holm {'YES' if c['rechaza'] else 'no'}")

    diffs = [detail[k]["diferencia"] for k in detail]
    print()
    print(f"  favourable to the circuit and with Holm: {wins} of {len(pvals)}")
    print(f"  mean advantage                   : {np.mean(diffs):+.4f}")
    print(f"  noise floor of section 19        : 0.1200")
    print(f"  P2 holds (does not exceed floor) : "
          f"{bool(abs(np.mean(diffs)) < 0.120)}")


if __name__ == "__main__":
    main()
