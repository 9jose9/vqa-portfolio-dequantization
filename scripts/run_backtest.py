"""El backtest con los competidores que faltaban.

El articulo auditado compara el VQA contra un unico rival, Markowitz de maximo
Sharpe, y reporta cinco anos elegidos de los disponibles. Aqui se corren todos
los anos con ventana completa, cinco competidores clasicos y varias semillas del
brazo cuantico, con y sin costes de transaccion.

El competidor que decide la conclusion es `equal_weight`. Esta citado en el
propio articulo --DeMiguel, Garlappi y Uppal (2009), referencia [2]-- y nunca se
ejecuta. Como la afirmacion central del articulo es que el VQA produce carteras
estructuralmente diversificadas, comparar contra la cartera diversificada por
definicion no es un extra: es el contraste de la hipotesis.
"""
from __future__ import annotations

import argparse
import warnings

import numpy as np
import pandas as pd

from vqaudit.backtest import run_years, summarise
from vqaudit.data import first_complete_year, load, window_shrinkage
from vqaudit.stats import (holm_bonferroni, paired_test, sharpe_standard_error,
                           stationary_bootstrap_ci)
from vqaudit.strategies import baseline_strategy, vqa_strategy

warnings.filterwarnings("ignore")

BASELINE_NAMES = ["equal_weight", "max_sharpe", "min_variance", "risk_parity", "inverse_vol"]


def build(seeds):
    arms = {name: baseline_strategy(name) for name in BASELINE_NAMES}
    for s in seeds:
        arms[f"vqa_seed{s}"] = vqa_strategy(seed=s)
    return arms


def run_universe(universe, years, seeds, cost_bps):
    prices = load(universe)
    arms = build(seeds)
    rows, monthly = [], {}
    for name, fn in arms.items():
        res = run_years(prices, years, fn, cost_bps=cost_bps)
        rows.append(summarise(res, name))
        monthly[name] = np.concatenate([r.monthly_returns for r in res])
    return pd.DataFrame(rows), monthly, prices


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--universes", nargs="+", default=["u5", "u10", "u15"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 0, 1, 2, 3])
    ap.add_argument("--cost-bps", type=float, default=0.0)
    ap.add_argument("--first-year", type=int, default=2016)
    ap.add_argument("--last-year", type=int, default=2024)
    ap.add_argument("--respect-availability", action="store_true",
                    help="empezar en el primer ano con ventana de 5 anos completa")
    args = ap.parse_args()

    for universe in args.universes:
        prices = load(universe)
        start = first_complete_year(prices) if args.respect_availability else args.first_year
        years = list(range(start, args.last_year + 1))

        print("=" * 78)
        print(f"UNIVERSO {universe}: {prices.shape[1]} activos, anos {years[0]}-{years[-1]}, "
              f"costes {args.cost_bps:.0f} pb")
        if not args.respect_availability:
            for y in years[:3]:
                info = window_shrinkage(prices, y)
                if info["fraccion_conservada"] < 0.99:
                    print(f"  aviso {y}: la ventana conserva "
                          f"{100*info['fraccion_conservada']:.0f}% de sus filas; "
                          f"incompletos {info['activos_incompletos']}")

        df, monthly, _ = run_universe(universe, years, args.seeds, args.cost_bps)
        df = df.sort_values("sharpe_agregado", ascending=False)
        print()
        print(df[["estrategia", "retorno_medio_anual", "sharpe_agregado",
                  "turnover_medio", "anos_positivos"]].to_string(
            index=False, float_format=lambda v: f"{v:9.4f}"))

        # Contraste pareado de cada brazo contra 1/N, con correccion de Holm.
        reference = monthly["equal_weight"]
        pvals, detail = {}, {}
        for name, series in monthly.items():
            if name == "equal_weight":
                continue
            t = paired_test(series, reference)
            pvals[name] = t["p"]
            detail[name] = t
        corrected = holm_bonferroni(pvals)

        print()
        print("Contraste pareado frente a 1/N (mensual), con Holm-Bonferroni:")
        for name in sorted(corrected, key=lambda k: corrected[k]["p"]):
            t, c = detail[name], corrected[name]
            print(f"  {name:16s} dif {t['diferencia_media']*100:+7.3f}%/mes  "
                  f"t {t['t']:+6.2f}  p {t['p']:.4f}  umbral {c['umbral']:.4f}  "
                  f"{'RECHAZA' if c['rechaza'] else 'no'}")

        print()
        print("Error tipico del Sharpe anual (Lo 2002), doce observaciones por ano:")
        for name in ("equal_weight", "max_sharpe", "vqa_seed42"):
            se = sharpe_standard_error(monthly[name][:12])
            print(f"  {name:16s} {se:.3f}")

        # El rango de anos va en el nombre. Sin el, la corrida que respeta la
        # disponibilidad de datos sobrescribia a la que empieza en 2016, porque
        # ambas usan coste cero.
        df.to_csv(
            f"results/backtest_{universe}_{int(args.cost_bps)}bps"
            f"_{years[0]}_{years[-1]}.csv", index=False)


if __name__ == "__main__":
    main()
