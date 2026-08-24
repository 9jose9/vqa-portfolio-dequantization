"""El orden alfabetico de los tickers cambia la cartera. Cuanto?

La cadena de CNOTs no es simetrica bajo permutacion de cables, asi que asignar
los activos a los qubits en un orden u otro produce carteras distintas. En el
articulo auditado ese orden lo fija `yfinance`, que devuelve las columnas
alfabeticamente: una decision que nadie tomo y que nadie reporto.

Este experimento mide su efecto. Se ejecuta el backtest completo bajo K
permutaciones aleatorias del orden de los activos. Todo lo demas es identico:
mismos precios, mismas fechas, mismo presupuesto, misma semilla del optimizador.
La unica diferencia es en que orden se escriben los tickers.

Si la dispersion entre permutaciones es comparable a la diferencia que el
articulo reporta frente a sus competidores, entonces esa diferencia no
distingue metodos: distingue ordenaciones del abecedario.
"""
from __future__ import annotations

import argparse
import warnings

import numpy as np
import pandas as pd

from vqaudit.backtest import run_years, summarise
from vqaudit.data import load
from vqaudit.strategies import baseline_strategy, vqa_strategy

warnings.filterwarnings("ignore")


def permuted_run(prices, years, n_perm, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for k in range(n_perm):
        order = list(prices.columns) if k == 0 else list(
            rng.permutation(prices.columns))
        res = run_years(prices[order], years, vqa_strategy())
        s = summarise(res, "vqa")
        s["permutacion"] = "alfabetica (la del articulo)" if k == 0 else f"aleatoria {k}"
        s["orden"] = ",".join(order)
        rows.append(s)
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--universe", default="u15")
    ap.add_argument("--n-perm", type=int, default=30)
    ap.add_argument("--first-year", type=int, default=2016)
    ap.add_argument("--last-year", type=int, default=2024)
    args = ap.parse_args()

    prices = load(args.universe)
    years = list(range(args.first_year, args.last_year + 1))
    print(f"universo {args.universe}: {prices.shape[1]} activos, anos {years[0]}-{years[-1]}")
    print(f"orden alfabetico: {list(prices.columns)}")
    print()

    df = permuted_run(prices, years, args.n_perm)
    df.to_csv(f"results/permutation_{args.universe}.csv", index=False)

    alpha = df.iloc[0]
    rest = df.iloc[1:]
    for metric, label in [("retorno_medio_anual", "retorno medio anual"),
                          ("sharpe_agregado", "Sharpe agregado"),
                          ("turnover_medio", "turnover medio")]:
        v = rest[metric]
        scale = 100 if "retorno" in metric else 1
        print(f"{label}")
        print(f"  orden del articulo : {alpha[metric]*scale:8.3f}")
        print(f"  permutaciones      : media {v.mean()*scale:8.3f}   sd {v.std(ddof=1)*scale:7.3f}"
              f"   min {v.min()*scale:8.3f}   max {v.max()*scale:8.3f}")
        print(f"  percentil del orden alfabetico: {100*(v < alpha[metric]).mean():5.1f}%")
        print()

    # Contexto: cuanto separa a las estrategias que el articulo compara?
    ref = {}
    for name in ("equal_weight", "max_sharpe"):
        ref[name] = summarise(run_years(prices, years, baseline_strategy(name)), name)
    spread = abs(ref["equal_weight"]["retorno_medio_anual"]
                 - ref["max_sharpe"]["retorno_medio_anual"])
    print(f"Para contexto, la diferencia de retorno medio entre 1/N y Markowitz "
          f"es {spread*100:.3f} puntos.")
    print(f"El rango que abre permutar el orden de los tickers es "
          f"{(rest['retorno_medio_anual'].max()-rest['retorno_medio_anual'].min())*100:.3f} puntos.")


if __name__ == "__main__":
    main()
