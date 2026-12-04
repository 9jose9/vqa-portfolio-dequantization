"""Run the strong VQA against the threshold declared in PRESPECIFICATION_STRONG_VQA.md.

There are no parameters to choose here: the four are fixed in the module and in
the frozen document. The only argument is the universe, and its default value is
the declared one.
"""
from __future__ import annotations

import argparse
import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from vqaudit.backtest import run_years, summarise
from vqaudit.data import first_complete_year, load
from vqaudit.sharpe_test import sharpe_difference_test
from vqaudit.stats import paired_test, stationary_bootstrap_ci
from vqaudit.strategies import baseline_strategy, vqa_strategy
from vqaudit.strong_vqa import order_invariance_error, strong_vqa_strategy

warnings.filterwarnings("ignore")

N_ORDERS = 64          # declared
BUDGET = 400           # declared
N_RESTARTS = 2         # declared
BASELINES = ["equal_weight", "max_sharpe", "min_variance", "risk_parity", "inverse_vol"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--universe", default="sectores")
    ap.add_argument("--first-year", type=int, default=None,
                    help="by default, the first with a complete window")
    args = ap.parse_args()

    declaration = json.loads(
        Path(f"results/threshold_{args.universe}.json").read_text())
    threshold = float(declaration["umbral_deflactado_z"])
    print(f"declared deflated threshold: z = {threshold:.4f}")
    print(f"undeflated threshold       : z = {declaration['umbral_sin_deflactar_z']}")
    print()

    prices = load(args.universe)
    years = list(range(args.first_year or first_complete_year(prices), 2025))
    print(f"universe {args.universe}: {prices.shape[1]} assets, {years[0]}-{years[-1]}")

    series, timings = {}, {}
    for name in BASELINES:
        t0 = time.time()
        res = run_years(prices, years, baseline_strategy(name))
        timings[name] = time.time() - t0
        series[name] = np.concatenate([r.monthly_returns for r in res])
        print(f"  {name} done ({timings[name]:.1f} s)")

    t0 = time.time()
    res = run_years(prices, years, vqa_strategy())
    timings["vqa_estandar"] = time.time() - t0
    series["vqa_estandar"] = np.concatenate([r.monthly_returns for r in res])
    print(f"  vqa_estandar done ({timings['vqa_estandar']:.1f} s)")

    t0 = time.time()
    strong = strong_vqa_strategy(budget=BUDGET, n_orders=N_ORDERS, n_restarts=N_RESTARTS)
    res_strong = run_years(prices, years, strong)
    timings["vqa_fuerte"] = time.time() - t0
    series["vqa_fuerte"] = np.concatenate([r.monthly_returns for r in res_strong])
    print(f"  vqa_fuerte done ({timings['vqa_fuerte']:.1f} s)")

    rows = []
    for name, values in series.items():
        rows.append({
            "estrategia": name,
            "retorno_medio_anual": float(np.mean([(1 + values[i:i + 12]).prod() - 1
                                                  for i in range(0, len(values), 12)])),
            "sharpe_agregado": float(values.mean() * 12 / (values.std(ddof=1) * np.sqrt(12))),
            "segundos": timings[name],
        })
    df = pd.DataFrame(rows).sort_values("sharpe_agregado", ascending=False)
    print()
    print(df.to_string(index=False, float_format=lambda v: f"{v:10.4f}"))

    # ---------------------------------------------------- the declared test
    reference = series["equal_weight"]
    print()
    print("DECLARED TEST  Sharpe difference against 1/N (Ledoit-Wolf)")
    print(f"{'strategy':16s} {'Sharpe diff':>11s} {'z':>8s} {'p':>8s} {'exceeds thr.':>13s}")
    results = []
    for name, values in series.items():
        if name == "equal_weight":
            continue
        lw = sharpe_difference_test(values, reference, n_boot=3000, block=6)
        wins = bool(lw["estadistico"] > threshold)
        results.append({"estrategia": name, **lw, "supera_umbral": wins})
        print(f"{name:16s} {lw['diferencia']:+11.4f} {lw['estadistico']:+8.3f} "
              f"{lw['p_bootstrap']:8.4f} {str(wins):>12s}")

    pd.DataFrame(results).to_csv(f"results/strong_vqa_{args.universe}.csv", index=False)

    # ---------------------------------------------- what is reported regardless
    strong_diff = series["vqa_fuerte"] - reference
    lo, hi = stationary_bootstrap_ci(strong_diff, n_boot=4000, block=6.0)
    t = paired_test(series["vqa_fuerte"], reference)
    print()
    print("STRONG VQA, detail")
    print(f"  mean difference        : {t['diferencia_media']*100:+.4f}%/month")
    print(f"  95% CI block bootstrap : [{lo*100:+.4f}, {hi*100:+.4f}]  "
          f"includes zero: {lo <= 0 <= hi}")
    print(f"  computational cost     : {timings['vqa_fuerte']:.0f} s against "
          f"{timings['max_sharpe']:.0f} s for Markowitz "
          f"({timings['vqa_fuerte']/max(timings['max_sharpe'],1e-9):.0f}x)")

    window = prices.loc[:"2021-12-31"].iloc[-1260:]
    residual = order_invariance_error(strong, window, n_trials=5)
    standard = order_invariance_error(vqa_strategy(), window, n_trials=5)
    print(f"  order invariance        : residual {residual:.4f} "
          f"against {standard:.4f} for the standard "
          f"({100*(1-residual/standard):.0f}% less)")


if __name__ == "__main__":
    main()
