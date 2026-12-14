"""H1 with the test that the plan requires, not with the raw table.

The ansatz sweep on the clean universe left `vqc_L2_chain` at 0.8883 and the
best classical control, `control_tanh`, at 0.8491. Printed like that, without a
standard error and with a single seed per cell, that pair of numbers reads as
an advantage of the circuit. Falsification criterion 1 of `ANALYSIS_PLAN.md`
asks for two more things:

    "Some circuit beats BOTH classical controls CONSISTENTLY, with matched
     budget and parameters, SURVIVING HOLM-BONFERRONI."

Both are tested here. Five seeds per arm, paired: the circuit and the controls
start from the same `seed`, see the same budget and have the same number of
parameters per layer. For each seed the circuit is tested against each control
with Ledoit-Wolf on the monthly series, and the whole family is corrected with
Holm.

The reference that makes the result falsifiable is not zero, it is the
initialisation noise: in section 9 five seeds of the VQA on this same universe
spanned 0.045 of Sharpe. If the advantage of the circuit over its control is
smaller than that, it is not an advantage of the circuit.
"""
from __future__ import annotations

import argparse


import numpy as np
import pandas as pd

from vqaudit.ansatz import classical_cosine, classical_tanh
from vqaudit.backtest import run_years, summarise
from vqaudit.data import first_complete_year, load
from vqaudit.sharpe_test import sharpe_difference_test
from vqaudit.stats import holm_bonferroni
from vqaudit.strategies import (baseline_strategy, fast_layered_vqa_strategy,
                                vqa_strategy)
from vqaudit.paths import RESULTS_DIR, quiet_third_party_warnings

quiet_third_party_warnings()

CIRCUIT = "vqc_L2_chain"
CONTROLS = ("control_cosine", "control_tanh")


def build(arm: str, seed: int):
    if arm == CIRCUIT:
        return fast_layered_vqa_strategy(2, "chain", seed=seed)
    if arm == "control_cosine":
        return vqa_strategy(readout=classical_cosine, seed=seed)
    if arm == "control_tanh":
        return vqa_strategy(readout=classical_tanh, seed=seed)
    raise ValueError(arm)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--universe", default="sector")
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 0, 1, 2, 3])
    ap.add_argument("--first-year", type=int, default=None)
    args = ap.parse_args()

    prices = load(args.universe)
    first = args.first_year or first_complete_year(prices)
    years = list(range(first, 2025))

    print(f"universe {args.universe}: {prices.shape[1]} assets, "
          f"years {years[0]}-{years[-1]}")
    print(f"circuit {CIRCUIT} against {' and '.join(CONTROLS)}, "
          f"seeds {args.seeds}")
    print()

    # Incremental saving: there are fifteen backtests and the two-layer circuit
    # costs on the order of a quarter of an hour each.
    csv_path = RESULTS_DIR / f"h1_runs_{args.universe}.csv"
    npz_path = RESULTS_DIR / f"h1_series_{args.universe}.npz"
    rows, series = [], {}
    if csv_path.exists() and npz_path.exists():
        rows = pd.read_csv(csv_path).to_dict("records")
        series = {k: v for k, v in np.load(npz_path).items()}
        print(f"resuming: {len(rows)} runs already done")

    plan = [(arm, seed) for arm in (CIRCUIT, *CONTROLS) for seed in args.seeds]
    plan.append(("equal_weight", -1))          # reference, does not depend on the seed

    for arm, seed in plan:
        key = f"{arm}_s{seed}" if seed >= 0 else arm
        if key in series:
            continue
        fn = baseline_strategy("equal_weight") if arm == "equal_weight" \
            else build(arm, seed)
        res = run_years(prices, years, fn)
        record = summarise(res, key)
        record["arm"], record["seed"] = arm, seed
        rows.append(record)
        series[key] = np.concatenate([r.monthly_returns for r in res])
        pd.DataFrame(rows).to_csv(csv_path, index=False)
        np.savez(npz_path, **series)
        print(f"  {key:24s} Sharpe {record['aggregate_sharpe']:.4f}")

    df = pd.DataFrame(rows)

    # ------------------------------------------------ dispersion across seeds
    print()
    print("DISPERSION ACROSS SEEDS")
    print(f"{'arm':16s} {'mean':>8s} {'sd':>8s} {'min':>8s} {'max':>8s} {'range':>8s}")
    spread = {}
    for arm in (CIRCUIT, *CONTROLS):
        block = df[df["arm"] == arm]["aggregate_sharpe"]
        spread[arm] = float(block.max() - block.min())
        print(f"{arm:16s} {block.mean():8.4f} {block.std(ddof=1):8.4f} "
              f"{block.min():8.4f} {block.max():8.4f} {spread[arm]:8.4f}")

    # ------------------------------------------------ paired test
    print()
    print("PAIRED TEST BY SEED (Ledoit-Wolf), circuit minus control")
    pvals, detail = {}, {}
    for control in CONTROLS:
        for seed in args.seeds:
            a, b = series[f"{CIRCUIT}_s{seed}"], series[f"{control}_s{seed}"]
            lw = sharpe_difference_test(a, b, n_boot=2000, block=6)
            name = f"{control}_s{seed}"
            pvals[name] = lw["p_bootstrap"]
            detail[name] = lw

    corrected = holm_bonferroni(pvals)
    print(f"{'comparison':24s} {'Sharpe diff':>11s} {'z':>8s} {'p':>8s} "
          f"{'threshold':>8s}  Holm")
    wins = 0
    for name in sorted(corrected, key=lambda k: corrected[k]["p"]):
        lw, c = detail[name], corrected[name]
        favourable = lw["difference"] > 0 and c["rejects"]
        wins += int(favourable)
        print(f"{name:24s} {lw['difference']:+11.4f} {lw['statistic']:8.3f} "
              f"{c['p']:8.4f} {c['threshold']:8.5f}  "
              f"{'YES' if c['rejects'] else 'no'}")

    # ------------------------------------------------ verdict
    diffs = [detail[f"{c}_s{s}"]["difference"]
             for c in CONTROLS for s in args.seeds]
    noise_floor = max(spread.values())

    print()
    print("VERDICT ON H1")
    print(f"  comparisons favourable to the circuit and with Holm: {wins} of {len(pvals)}")
    print(f"  the circuit wins in sign in                        : "
          f"{sum(d > 0 for d in diffs)} of {len(diffs)}")
    print(f"  mean advantage over the controls                  : {np.mean(diffs):+.4f}")
    print(f"  largest range across seeds of a single arm        : {noise_floor:.4f}")
    print(f"  the advantage exceeds the initialisation noise    : "
          f"{bool(abs(np.mean(diffs)) > noise_floor)}")
    print()
    if wins == len(pvals):
        print("  H1 FALSIFIED under criterion 1 of the plan: the circuit beats")
        print("  both controls in all seeds and survives Holm.")
    elif wins:
        print(f"  H1 NOT falsified: the advantage is not consistent ({wins} of "
              f"{len(pvals)} comparisons).")
    else:
        print("  H1 NOT falsified: no comparison survives Holm.")

    df.to_csv(csv_path, index=False)


if __name__ == "__main__":
    main()
