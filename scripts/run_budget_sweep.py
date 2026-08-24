"""La prediccion falsable: mas presupuesto destruye la ventaja.

Si la cartera del VQA se parece a 1/N porque el optimizador se detiene antes de
llegar al optimo, entonces aumentar el presupuesto debe (a) alejar la solucion
de la equiponderada, (b) acercarla al optimo de Markowitz, y (c) empeorar su
resultado fuera de muestra, porque ese optimo sobreajusta mu y Sigma.

Las tres cosas juntas son una prediccion arriesgada. Si el VQA mantuviera su
ventaja al optimizar mejor, la explicacion por infra-optimizacion quedaria
refutada y habria que buscar otra. Por eso se corre.
"""
from __future__ import annotations

import argparse
import warnings

import numpy as np
import pandas as pd

from vqaudit.backtest import run_years, summarise
from vqaudit.data import load
from vqaudit.strategies import baseline_strategy, vqa_strategy
from vqaudit.weights import equal_weight_fraction

warnings.filterwarnings("ignore")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--universe", default="u15")
    ap.add_argument("--budgets", nargs="+", type=int, default=[0, 25, 100, 400, 1600])
    ap.add_argument("--first-year", type=int, default=2016)
    ap.add_argument("--last-year", type=int, default=2024)
    args = ap.parse_args()

    prices = load(args.universe)
    years = list(range(args.first_year, args.last_year + 1))
    print(f"universo {args.universe}, anos {years[0]}-{years[-1]}")
    print("el presupuesto 100 es el del articulo auditado")
    print()

    rows = []
    for budget in args.budgets:
        res = run_years(prices, years, vqa_strategy(budget=budget))
        record = summarise(res, f"vqa_budget{budget}")
        record["presupuesto"] = budget
        record["fraccion_equiponderada"] = float(
            np.mean([equal_weight_fraction(w) for r in res for w in r.weights.values()])
        )
        rows.append(record)
        print(f"  presupuesto {budget:5d} listo")

    for name in ("equal_weight", "max_sharpe"):
        res = run_years(prices, years, baseline_strategy(name))
        record = summarise(res, name)
        record["presupuesto"] = np.nan
        record["fraccion_equiponderada"] = float(
            np.mean([equal_weight_fraction(w) for r in res for w in r.weights.values()])
        )
        rows.append(record)

    df = pd.DataFrame(rows)
    df.to_csv(f"results/budget_sweep_{args.universe}.csv", index=False)
    print()
    print(
        df[["estrategia", "retorno_medio_anual", "sharpe_agregado",
            "turnover_medio", "fraccion_equiponderada"]].to_string(
            index=False, float_format=lambda v: f"{v:9.4f}")
    )

    sweep = df[df["presupuesto"].notna()].sort_values("presupuesto")
    budgets = list(sweep["presupuesto"])
    frac = sweep["fraccion_equiponderada"].to_numpy()
    sharpe = sweep["sharpe_agregado"].to_numpy()

    print()
    print("(a) al subir el presupuesto la cartera se aleja de 1/N")
    print(f"    fraccion equiponderada: {' -> '.join(f'{v:.3f}' for v in frac)}")
    print(f"    monotona decreciente  : {bool(np.all(np.diff(frac) <= 1e-9))}")
    print()
    print("(c) y su resultado fuera de muestra empeora")
    print(f"    Sharpe agregado: {' -> '.join(f'{v:.3f}' for v in sharpe)}")
    if 100.0 in budgets:
        idx = budgets.index(100.0)
        print(f"    el mayor presupuesto queda por debajo del del articulo: "
              f"{bool(sharpe[-1] < sharpe[idx])}")


if __name__ == "__main__":
    main()
