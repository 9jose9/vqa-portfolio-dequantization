"""Genera las figuras a partir de los resultados ya calculados."""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from vqaudit.backtest import run_years
from vqaudit.data import load
from vqaudit.figures import (figure_budget, figure_noise_control,
                             figure_permutation, figure_weight_blocks)
from vqaudit.strategies import vqa_strategy

warnings.filterwarnings("ignore")

UNIVERSE = "u15"
YEARS = list(range(2016, 2025))


def blocks():
    """Pesos mes a mes con el presupuesto que revela la estructura.

    Se usa 400 y no el 100 del articulo porque con 100 el optimizador no llega a
    la frontera y los bloques quedan difuminados. La figura ilustra el
    mecanismo; la tabla de resultados usa el presupuesto original.
    """
    prices = load(UNIVERSE)
    res = run_years(prices, YEARS, vqa_strategy(budget=400))
    weights = {d: w for r in res for d, w in r.weights.items()}
    return figure_weight_blocks(weights, list(prices.columns))


def permutation():
    df = pd.read_csv(f"results/permutation_{UNIVERSE}.csv")
    alphabetical = float(df.iloc[0]["retorno_medio_anual"])
    rest = df.iloc[1:]["retorno_medio_anual"].to_numpy()

    back = pd.read_csv(f"results/backtest_{UNIVERSE}_0bps.csv").set_index("estrategia")
    spread = abs(float(back.loc["equal_weight", "retorno_medio_anual"])
                 - float(back.loc["max_sharpe", "retorno_medio_anual"]))
    return figure_permutation(rest, alphabetical, spread)


def budget():
    df = pd.read_csv(f"results/budget_sweep_{UNIVERSE}.csv")
    sweep = df[df["presupuesto"].notna()].sort_values("presupuesto")
    reference = float(df.loc[df["estrategia"] == "equal_weight", "sharpe_agregado"].iloc[0])
    return figure_budget(
        [int(b) for b in sweep["presupuesto"]],
        sweep["sharpe_agregado"].to_numpy(),
        sweep["fraccion_equiponderada"].to_numpy(),
        reference,
    )


def noise():
    df = pd.read_csv(f"results/random_tilt_{UNIVERSE}.csv").set_index("estrategia")
    noise_rows = df[df.index.str.startswith("ruido")]
    return figure_noise_control(
        float(df.loc["vqa_seed42", "sharpe_agregado"]),
        noise_rows["sharpe_agregado"].to_numpy(),
        float(df.loc["equal_weight", "sharpe_agregado"]),
    )


if __name__ == "__main__":
    for name, fn in [("bloques", blocks), ("permutacion", permutation),
                     ("presupuesto", budget), ("ruido", noise)]:
        try:
            print(f"{name:14s} -> {fn()}")
        except FileNotFoundError as exc:
            print(f"{name:14s} pendiente: falta {exc.filename}")
