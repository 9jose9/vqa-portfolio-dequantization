"""Genera las figuras a partir de los resultados ya calculados.

Estaba fijado a `u15`, que es el universo con sesgo de supervivencia y el unico
donde el metodo parece funcionar. Las conclusiones del trabajo descansan ahora en
sectores y amplio, de modo que ilustrarlas con figuras de u15 seria enseñar el
caso favorable. Se parametriza por universo y se generan las tres versiones, con
el nombre del universo en el fichero para que ninguna pise a otra.
"""
from __future__ import annotations

import argparse
import warnings

from pathlib import Path

import numpy as np
import pandas as pd

from vqaudit.backtest import run_years
from vqaudit.data import first_complete_year, load
from vqaudit.figures import (figure_budget, figure_noise_control,
                             figure_permutation, figure_weight_blocks)
from vqaudit.strategies import vqa_strategy

warnings.filterwarnings("ignore")

RESULTS = Path("results")

# `first_complete_year` devuelve 2005 para amplio, pero toda la bateria del
# universo amplio se ejecuto con 2006 --es lo que fija `run_all_3.sh`, y el
# comentario de `data.py` dice 2006--. La figura de bloques recalcula el backtest
# en lugar de leerlo de un CSV, asi que sin esto dibujaria un ano que ninguna
# tabla contiene.
FIRST_YEAR = {"amplio": 2006}


def _first_existing(*candidates: str) -> Path:
    """Los ficheros de un mismo experimento no siguen una convencion unica.

    `permutation_u15.csv` frente a `permtest_sectores.csv`, y los backtests de
    los universos limpios llevan el rango de anos en el nombre. En lugar de
    renombrar resultados ya publicados --que romperia las referencias de
    `findings.md`-- se resuelve aqui.
    """
    for candidate in candidates:
        matches = sorted(RESULTS.glob(candidate))
        if matches:
            return matches[0]
    raise FileNotFoundError(f"ninguno de {candidates} en {RESULTS}")


def blocks(universe: str, years: list[int]):
    """Pesos mes a mes con el presupuesto que revela la estructura.

    Se usa 400 y no el 100 del articulo porque con 100 el optimizador no llega a
    la frontera y los bloques quedan difuminados. La figura ilustra el
    mecanismo; la tabla de resultados usa el presupuesto original.
    """
    prices = load(universe)
    res = run_years(prices, years, vqa_strategy(budget=400))
    weights = {d: w for r in res for d, w in r.weights.items()}
    return figure_weight_blocks(weights, list(prices.columns),
                                name=f"weight_blocks_{universe}")


def permutation(universe: str, years: list[int]):
    df = pd.read_csv(_first_existing(f"permutation_{universe}.csv",
                                     f"permtest_{universe}.csv"))
    original = float(df.iloc[0]["retorno_medio_anual"])
    rest = df.iloc[1:]["retorno_medio_anual"].to_numpy()

    back = pd.read_csv(_first_existing(
        f"backtest_{universe}_0bps.csv",
        f"backtest_{universe}_0bps_*.csv")).set_index("estrategia")
    spread = abs(float(back.loc["equal_weight", "retorno_medio_anual"])
                 - float(back.loc["max_sharpe", "retorno_medio_anual"]))
    return figure_permutation(rest, original, spread,
                              name=f"permutation_{universe}")


def budget(universe: str, years: list[int]):
    df = pd.read_csv(RESULTS / f"budget_sweep_{universe}.csv")
    sweep = df[df["presupuesto"].notna()].sort_values("presupuesto")
    reference = float(df.loc[df["estrategia"] == "equal_weight",
                             "sharpe_agregado"].iloc[0])
    return figure_budget(
        [int(b) for b in sweep["presupuesto"]],
        sweep["sharpe_agregado"].to_numpy(),
        sweep["fraccion_equiponderada"].to_numpy(),
        reference,
        name=f"budget_{universe}",
    )


def noise(universe: str, years: list[int]):
    df = pd.read_csv(RESULTS / f"random_tilt_{universe}.csv").set_index("estrategia")
    noise_rows = df[df.index.str.startswith("ruido")]
    return figure_noise_control(
        float(df.loc["vqa_seed42", "sharpe_agregado"]),
        noise_rows["sharpe_agregado"].to_numpy(),
        float(df.loc["equal_weight", "sharpe_agregado"]),
        name=f"noise_control_{universe}",
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--universes", nargs="+",
                    default=["sectores", "amplio", "u15"])
    args = ap.parse_args()

    for universe in args.universes:
        prices = load(universe)
        first = FIRST_YEAR.get(universe, first_complete_year(prices))
        years = list(range(first, 2025))
        print(f"=== {universe}: {prices.shape[1]} activos, "
              f"{years[0]}-{years[-1]} ===")
        for name, fn in [("bloques", blocks), ("permutacion", permutation),
                         ("presupuesto", budget), ("ruido", noise)]:
            try:
                print(f"  {name:14s} -> {fn(universe, years)}")
            except FileNotFoundError as exc:
                print(f"  {name:14s} pendiente: falta {exc}")
            except KeyError as exc:
                print(f"  {name:14s} pendiente: falta la columna o fila {exc}")


if __name__ == "__main__":
    main()
