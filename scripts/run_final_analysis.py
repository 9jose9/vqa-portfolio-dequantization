"""Inferencia corregida, sobre la metrica declarada y con la busqueda contabilizada.

Reune los tres arreglos que faltaban en el analisis principal:

  2. **Dependencia serial.** La serie de diferencias mensuales frente a 1/N tiene
     autocorrelaciones de 0.16 a 0.23, de modo que un intervalo iid es demasiado
     estrecho. Se usa bootstrap estacionario de bloques.

  3. **Metrica declarada.** El plan fija el Sharpe agregado como primaria, asi
     que se contrasta el Sharpe y no solo el retorno medio, con Ledoit-Wolf.

  4. **Contabilidad de la busqueda.** Holm controla dentro de una familia
     declarada; no controla haber evaluado universos, semillas, presupuestos,
     ansatze, entrelazadores, costes y permutaciones sobre los mismos meses. Se
     deflacta el mejor resultado por el maximo esperado por azar, con la
     correlacion entre configuraciones estimada de sus propias series.
"""
from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from vqaudit.backtest import run_years
from vqaudit.data import first_complete_year, load
from vqaudit.deflation import (average_correlation, critical_z, deflated_pvalue,
                               effective_trials)
from vqaudit.sharpe_test import sharpe_difference_test
from vqaudit.stats import paired_test, stationary_bootstrap_ci
from vqaudit.strategies import baseline_strategy, vqa_strategy

warnings.filterwarnings("ignore")

BASELINES = ["equal_weight", "max_sharpe", "min_variance", "risk_parity", "inverse_vol"]


def collect(prices, years, seeds, cost_bps):
    series = {}
    for name in BASELINES:
        res = run_years(prices, years, baseline_strategy(name), cost_bps=cost_bps)
        series[name] = np.concatenate([r.monthly_returns for r in res])
    for s in seeds:
        res = run_years(prices, years, vqa_strategy(seed=s), cost_bps=cost_bps)
        series[f"vqa_seed{s}"] = np.concatenate([r.monthly_returns for r in res])
    return series


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--universes", nargs="+", default=["u5", "u10", "u15", "sectores"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 0, 1, 2, 3])
    ap.add_argument("--cost-bps", type=float, default=0.0)
    ap.add_argument("--n-configs", type=int, default=None,
                    help="configuraciones evaluadas en todo el proyecto; "
                         "por defecto se lee de results/configuration_ledger.json")
    args = ap.parse_args()

    ledger_path = Path("results/configuration_ledger.json")
    if args.n_configs is not None:
        n_configs = args.n_configs
    elif ledger_path.exists():
        n_configs = int(json.loads(ledger_path.read_text())["total"])
    else:
        n_configs = None

    all_z, all_series = {}, {}
    rows = []

    for universe in args.universes:
        prices = load(universe)
        years = list(range(first_complete_year(prices), 2025))
        series = collect(prices, years, args.seeds, args.cost_bps)
        reference = series["equal_weight"]

        print("=" * 78)
        print(f"UNIVERSO {universe}: {prices.shape[1]} activos, "
              f"anos {years[0]}-{years[-1]}, {len(reference)} meses, "
              f"costes {args.cost_bps:.0f} pb")
        print()
        print(f"{'estrategia':16s} {'dif %/mes':>10s} {'IC95 bloques':>22s} "
              f"{'Sharpe':>8s} {'p LW':>7s}")

        for name, values in series.items():
            if name == "equal_weight":
                continue
            diff = values - reference
            lo, hi = stationary_bootstrap_ci(diff, n_boot=3000, block=6.0)
            lw = sharpe_difference_test(values, reference, n_boot=1500, block=6)
            t = paired_test(values, reference)

            key = f"{universe}:{name}"
            all_series[key] = diff
            all_z[key] = lw["estadistico"]
            rows.append({
                "universo": universe, "estrategia": name,
                "dif_media_mensual": t["diferencia_media"],
                "ic95_lo": lo, "ic95_hi": hi,
                "ic_incluye_cero": bool(lo <= 0 <= hi),
                "sharpe": lw["sharpe_a"], "sharpe_1n": lw["sharpe_b"],
                "dif_sharpe": lw["diferencia"], "z_sharpe": lw["estadistico"],
                "p_ledoit_wolf": lw["p_bootstrap"],
            })
            print(f"{name:16s} {t['diferencia_media']*100:+10.4f} "
                  f"[{lo*100:+8.4f},{hi*100:+8.4f}] {lw['diferencia']:+8.4f} "
                  f"{lw['p_bootstrap']:7.4f}")
        print()

    df = pd.DataFrame(rows)
    df.to_csv(f"results/final_analysis_{int(args.cost_bps)}bps.csv", index=False)

    # ---------------------------------------------------------- deflacion
    print("=" * 78)
    print("CONTABILIDAD DE LA BUSQUEDA")
    rho = average_correlation(all_series)
    best_key = max(all_z, key=lambda k: all_z[k])
    best_z = all_z[best_key]

    print(f"  comparaciones en esta tabla        : {len(all_z)}")
    print(f"  correlacion media entre ellas      : {rho:.4f}")
    if n_configs is None:
        n_configs = len(all_z)
        print("  aviso: sin registro de configuraciones; se usa solo esta tabla,")
        print("         lo cual SUBESTIMA la busqueda real del proyecto.")
    print(f"  configuraciones contabilizadas     : {n_configs}")
    print(f"  equivalente independiente          : {effective_trials(n_configs, rho):.1f}")
    print()
    print(f"  mejor estadistico observado        : {best_key} con z = {best_z:.4f}")
    print(f"  umbral deflactado al 5%            : {critical_z(n_configs, rho, 0.05):.4f}")
    print(f"  p deflactado                       : "
          f"{deflated_pvalue(best_z, n_configs, rho):.4f}")
    print(f"  sobrevive a la deflacion           : "
          f"{best_z > critical_z(n_configs, rho, 0.05)}")


if __name__ == "__main__":
    main()
