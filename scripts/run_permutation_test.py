"""Contraste de permutacion, no descripcion.

La version anterior media la dispersion bajo reordenamiento y la reportaba. Es
informativo pero no es un contraste, y ademas con treinta permutaciones el valor
p minimo alcanzable seria 1/31.

Hay que separar dos preguntas que se confunden con facilidad.

**Pregunta 1: es especial el orden alfabetico?** Nula: los ordenes son
intercambiables. Se compara el resultado bajo el orden que usa el articulo con
la distribucion bajo ordenes aleatorios. La respuesta esperada es que no lo es,
y eso solo dice que el numero publicado es una realizacion cualquiera.

**Pregunta 2: bate el METODO a 1/N?** Aqui el orden no es parte del metodo: es
una arbitrariedad que el usuario no elige de forma informada. Un practicante que
aplicase este algoritmo obtendria un orden cualquiera. La estrategia bien
definida es, por tanto, la **marginalizada**: promediar sobre ordenes. Se
construye su serie mensual y se contrasta contra 1/N con bootstrap por bloques y
con el contraste de Sharpe de Ledoit-Wolf.

Y por separado se reporta la **dispersion entre ordenes**, que es la medida de
reproducibilidad: cuanto se aleja del numero publicado quien repita el
procedimiento sin usar el mismo abecedario.
"""
from __future__ import annotations

import argparse
import warnings

import numpy as np
import pandas as pd

from vqaudit.backtest import run_years, summarise
from vqaudit.data import first_complete_year, load
from vqaudit.sharpe_test import sharpe_difference_test
from vqaudit.stats import paired_test, stationary_bootstrap_ci
from vqaudit.strategies import baseline_strategy, vqa_strategy

warnings.filterwarnings("ignore")


def monthly_series(prices, years, strategy):
    return np.concatenate([r.monthly_returns for r in run_years(prices, years, strategy)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--universe", default="u15")
    ap.add_argument("--n-perm", type=int, default=200)
    ap.add_argument("--first-year", type=int, default=None,
                    help="por defecto, el primero con ventana de cinco anos completa")
    ap.add_argument("--last-year", type=int, default=2024)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    prices = load(args.universe)
    start = args.first_year or first_complete_year(prices)
    years = list(range(start, args.last_year + 1))
    columns = list(prices.columns)

    print(f"universo {args.universe}: {len(columns)} activos, anos {years[0]}-{years[-1]}")
    print(f"orden original: {columns}")
    print(f"{args.n_perm} permutaciones")
    print()

    reference = monthly_series(prices, years, baseline_strategy("equal_weight"))

    rng = np.random.default_rng(args.seed)
    series, summaries = [], []
    for k in range(args.n_perm + 1):
        order = columns if k == 0 else list(rng.permutation(columns))
        res = run_years(prices[order], years, vqa_strategy())
        s = summarise(res, "vqa")
        s["permutacion"] = "original" if k == 0 else k
        summaries.append(s)
        series.append(np.concatenate([r.monthly_returns for r in res]))
        if k % 25 == 0:
            print(f"  {k}/{args.n_perm}")

    observed, permuted = series[0], np.array(series[1:])
    table = pd.DataFrame(summaries)
    table.to_csv(f"results/permtest_{args.universe}.csv", index=False)

    # --- Pregunta 1: es especial el orden original?
    obs_stat = float((observed - reference).mean())
    perm_stats = (permuted - reference).mean(axis=1)
    p_order = float((np.abs(perm_stats) >= abs(obs_stat)).sum() + 1) / (len(perm_stats) + 1)
    print()
    print("PREGUNTA 1  es especial el orden original?")
    print(f"  ventaja con el orden original : {obs_stat*100:+.4f}%/mes")
    print(f"  percentil en la nula          : {100*(perm_stats < obs_stat).mean():.1f}%")
    print(f"  p (bilateral)                 : {p_order:.4f}")

    # --- Pregunta 2: bate el metodo, marginalizado sobre ordenes, a 1/N?
    marginal = permuted.mean(axis=0)
    diff = marginal - reference
    t = paired_test(marginal, reference)
    lo, hi = stationary_bootstrap_ci(diff, n_boot=4000, block=6.0)
    lw = sharpe_difference_test(marginal, reference, n_boot=2000, block=6)

    print()
    print("PREGUNTA 2  bate el metodo marginalizado sobre ordenes a 1/N?")
    print(f"  diferencia media        : {t['diferencia_media']*100:+.4f}%/mes")
    print(f"  IC95 bootstrap bloques  : [{lo*100:+.4f}, {hi*100:+.4f}]  "
          f"incluye cero: {lo <= 0 <= hi}")
    print(f"  Sharpe marginalizado    : {lw['sharpe_a']:.4f}  frente a 1/N {lw['sharpe_b']:.4f}")
    print(f"  Ledoit-Wolf p           : {lw['p_bootstrap']:.4f}")

    # --- Reproducibilidad
    returns = table.iloc[1:]["retorno_medio_anual"].to_numpy()
    original = float(table.iloc[0]["retorno_medio_anual"])
    print()
    print("REPRODUCIBILIDAD  que obtiene quien no use el mismo orden")
    print(f"  publicado con el orden original : {original*100:.2f}%")
    print(f"  intervalo del 90% entre ordenes : "
          f"[{np.quantile(returns, 0.05)*100:.2f}%, {np.quantile(returns, 0.95)*100:.2f}%]")
    print(f"  rango completo                  : "
          f"[{returns.min()*100:.2f}%, {returns.max()*100:.2f}%]")


if __name__ == "__main__":
    main()
