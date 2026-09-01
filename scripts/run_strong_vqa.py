"""Ejecuta el VQA fuerte contra el umbral declarado en PRESPECIFICATION_STRONG_VQA.md.

No hay parametros que elegir aqui: los cuatro estan fijados en el modulo y en el
documento congelado. El unico argumento es el universo, y su valor por defecto es
el declarado.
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

N_ORDERS = 64          # declarado
BUDGET = 400           # declarado
N_RESTARTS = 2         # declarado
BASELINES = ["equal_weight", "max_sharpe", "min_variance", "risk_parity", "inverse_vol"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--universe", default="sectores")
    ap.add_argument("--first-year", type=int, default=None,
                    help="por defecto, el primero con ventana completa")
    args = ap.parse_args()

    declaration = json.loads(
        Path(f"results/threshold_{args.universe}.json").read_text())
    threshold = float(declaration["umbral_deflactado_z"])
    print(f"umbral deflactado declarado: z = {threshold:.4f}")
    print(f"umbral sin deflactar       : z = {declaration['umbral_sin_deflactar_z']}")
    print()

    prices = load(args.universe)
    years = list(range(args.first_year or first_complete_year(prices), 2025))
    print(f"universo {args.universe}: {prices.shape[1]} activos, {years[0]}-{years[-1]}")

    series, timings = {}, {}
    for name in BASELINES:
        t0 = time.time()
        res = run_years(prices, years, baseline_strategy(name))
        timings[name] = time.time() - t0
        series[name] = np.concatenate([r.monthly_returns for r in res])
        print(f"  {name} listo ({timings[name]:.1f} s)")

    t0 = time.time()
    res = run_years(prices, years, vqa_strategy())
    timings["vqa_estandar"] = time.time() - t0
    series["vqa_estandar"] = np.concatenate([r.monthly_returns for r in res])
    print(f"  vqa_estandar listo ({timings['vqa_estandar']:.1f} s)")

    t0 = time.time()
    strong = strong_vqa_strategy(budget=BUDGET, n_orders=N_ORDERS, n_restarts=N_RESTARTS)
    res_strong = run_years(prices, years, strong)
    timings["vqa_fuerte"] = time.time() - t0
    series["vqa_fuerte"] = np.concatenate([r.monthly_returns for r in res_strong])
    print(f"  vqa_fuerte listo ({timings['vqa_fuerte']:.1f} s)")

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

    # ---------------------------------------------------- el contraste declarado
    reference = series["equal_weight"]
    print()
    print("CONTRASTE DECLARADO  diferencia de Sharpe frente a 1/N (Ledoit-Wolf)")
    print(f"{'estrategia':16s} {'dif Sharpe':>11s} {'z':>8s} {'p':>8s} {'supera umbral':>13s}")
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

    # ---------------------------------------------- lo que se reporta pase que pase
    strong_diff = series["vqa_fuerte"] - reference
    lo, hi = stationary_bootstrap_ci(strong_diff, n_boot=4000, block=6.0)
    t = paired_test(series["vqa_fuerte"], reference)
    print()
    print("VQA FUERTE, detalle")
    print(f"  diferencia media       : {t['diferencia_media']*100:+.4f}%/mes")
    print(f"  IC95 bootstrap bloques : [{lo*100:+.4f}, {hi*100:+.4f}]  "
          f"incluye cero: {lo <= 0 <= hi}")
    print(f"  coste computacional    : {timings['vqa_fuerte']:.0f} s frente a "
          f"{timings['max_sharpe']:.0f} s de Markowitz "
          f"({timings['vqa_fuerte']/max(timings['max_sharpe'],1e-9):.0f}x)")

    window = prices.loc[:"2021-12-31"].iloc[-1260:]
    residual = order_invariance_error(strong, window, n_trials=5)
    standard = order_invariance_error(vqa_strategy(), window, n_trials=5)
    print(f"  invariancia al orden    : residual {residual:.4f} "
          f"frente a {standard:.4f} del estandar "
          f"({100*(1-residual/standard):.0f}% menos)")


if __name__ == "__main__":
    main()
