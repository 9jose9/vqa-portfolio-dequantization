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
from vqaudit.figures import (figure_budget, figure_effort_robustness,
                             figure_noise_collapse, figure_noise_control,
                             figure_permutation, figure_size_scaling,
                             figure_weight_blocks)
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
    # Se prefiere `permtest_*` (200 permutaciones), que es el que usa la tabla
    # de fuentes de variacion. Antes iba primero `permutation_*`, de modo que la
    # figura de u15 salia de 29 permutaciones sobre 2016-2024 mientras la tabla
    # citaba 200 sobre 2018-2024.
    df = pd.read_csv(_first_existing(f"permtest_{universe}.csv",
                                     f"permutation_{universe}.csv"))
    original = float(df.iloc[0]["retorno_medio_anual"])
    rest = df.iloc[1:]["retorno_medio_anual"].to_numpy()
    n_years = int(df.iloc[0]["anos"])

    # La banda entre metodos se toma del backtest que cubre los MISMOS anos que
    # las permutaciones. De u15 hay dos, de siete y de nueve anos, y mezclarlos
    # dibuja una banda de un periodo sobre una distribucion de otro.
    back = None
    for path in sorted(RESULTS.glob(f"backtest_{universe}_0bps*.csv")):
        candidate = pd.read_csv(path).set_index("estrategia")
        if int(candidate["anos"].iloc[0]) == n_years:
            back = candidate
    if back is None:
        raise FileNotFoundError(f"backtest de {universe} con {n_years} anos")
    spread = abs(float(back.loc["equal_weight", "retorno_medio_anual"])
                 - float(back.loc["max_sharpe", "retorno_medio_anual"]))
    return figure_permutation(rest, original, spread,
                              name=f"permutation_{universe}",
                              period=f"{2025 - n_years}-2024")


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


# --------------------------------------------------------------------------
# Figuras que no dependen del universo o que lo combinan. Todo el texto visible
# va en INGLES, porque sale impreso en el articulo; los comentarios siguen en
# castellano como el resto del repositorio.
# --------------------------------------------------------------------------

NOISE_NOTE = {
    "sectores": "no longer selecting,\nyet still ABOVE\nthe benchmark",
    "amplio": "no longer selecting,\nand INDISTINGUISHABLE\nfrom the benchmark",
}
NOISE_TITLE = {
    "sectores": "sector universe, 9 assets, 2004-2024",
    "amplio": "broad universe, 32 assets, 2006-2024",
}


def noise_collapse(universe: str):
    """El colapso hacia 1/N al subir el ruido. La figura central del articulo."""
    df = pd.read_csv(RESULTS / f"noise_sweep_{universe}.csv")
    sweep = df[df["p"].notna()].sort_values("p")
    reference = float(df.loc[df["estrategia"] == "equal_weight",
                             "sharpe_agregado"].iloc[0])
    return figure_noise_collapse(
        list(sweep["p"]),
        sweep["fraccion_equiponderada"].to_numpy(),
        sweep["sharpe_agregado"].to_numpy(),
        reference,
        universe_label=NOISE_TITLE.get(universe, universe),
        note=NOISE_NOTE.get(universe),
        name=f"noise_collapse_{universe}",
    )


def size_scaling(universe: str = "amplio"):
    """El circuito queda entre 1/N y la minima varianza a todos los tamanos."""
    df = pd.read_csv(RESULTS / f"size_sweep_{universe}.csv")
    classical = df[~df["brazo"].isin(["vqa", "equal_weight"])]
    sizes = [int(n) for n in sorted(df["n"].unique())]
    media, sd = {}, {}
    for brazo in ("vqa", "equal_weight", "min_variance"):
        por_n = df[df["brazo"] == brazo].groupby("n")["sharpe_agregado"]
        media[brazo] = por_n.mean().to_numpy()
        sd[brazo] = por_n.std(ddof=1).to_numpy()
    # El mejor clasico se elige DENTRO de cada extraccion y luego se promedia;
    # elegirlo sobre la media favoreceria al circuito.
    best = (classical.groupby(["n", "extraccion"])["sharpe_agregado"].max()
            .groupby("n").mean().to_numpy())
    return figure_size_scaling(sizes, media["vqa"], best, media["equal_weight"],
                               min_variance=media["min_variance"], sd=sd,
                               n_draws=int(df["extraccion"].nunique()))


def effort_robustness(universe: str = "sectores"):
    """El control clasico llega al mismo optimo desde cualquier sitio."""
    df = pd.read_csv(RESULTS / f"effort_sweep_{universe}.csv")
    arms = {k: df[df["brazo"] == k]["coste_medio"].to_numpy()
            for k in ("control_coseno", "control_tanh", "vqc_L1_chain")}
    return figure_effort_robustness(
        arms, ["cosine control", "tanh control", "circuit L1 chain"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--universes", nargs="+",
                    default=["sectores", "amplio", "u15"])

    ap.add_argument("--solo-desde-resultados", action="store_true",
                    help="regenera solo las figuras que se leen de results/, "
                         "sin recalcular ningun backtest")
    args = ap.parse_args()

    if args.solo_desde_resultados:
        print(permutation("u15", []))
        print(budget("sectores", []))
        for u in ("sectores", "amplio"):
            print(noise_collapse(u))
        print(size_scaling("amplio"))
        return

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

    print("=== figuras globales ===")
    for name, fn, arg in [("ruido sectores", noise_collapse, "sectores"),
                          ("ruido amplio", noise_collapse, "amplio"),
                          ("tamano", size_scaling, "amplio"),
                          ("esfuerzo", effort_robustness, "sectores")]:
        try:
            print(f"  {name:14s} -> {fn(arg)}")
        except FileNotFoundError as exc:
            print(f"  {name:14s} pendiente: falta {exc}")


if __name__ == "__main__":
    main()
