"""Como depende el resultado del TAMANO del universo, con todo lo demas fijo.

Pre-especificado en `ANALYSIS_PLAN.md`, seccion «Pre-especificacion del barrido
de tamano». Las predicciones P1, P2 y P3 estan declaradas alli antes de ejecutar
esto, y se contrastan al final las tres, salgan como salgan.

Lo que hay hoy en el proyecto no es un contraste de tamano: son cinco universos
que difieren en tamano *y* en periodo, clase de activo y sesgo de supervivencia.
Aqui solo cambia `n`. Subconjuntos anidados del universo amplio —cada extraccion
sortea una permutacion de los treinta y dos tickers y toma los `n` primeros, de
modo que el subconjunto de tamano 8 esta contenido en el de 12— y dentro de cada
subconjunto los activos se listan en orden alfabetico, que es la convencion del
proveedor, para no confundir tamano con orden.
"""
from __future__ import annotations

import argparse
import warnings

from pathlib import Path

import numpy as np
import pandas as pd

from vqaudit.backtest import run_years, summarise
from vqaudit.data import load
from vqaudit.strategies import baseline_strategy, vqa_strategy
from vqaudit.weights import equal_weight_fraction

warnings.filterwarnings("ignore")

SIZES = [4, 8, 12, 16, 20, 24, 28, 32]
SEEDS = [42, 0, 1, 2, 3]          # una por extraccion, de la lista declarada
BASELINES = ["equal_weight", "max_sharpe", "min_variance", "risk_parity",
             "inverse_vol"]


def nested_subsets(tickers: list[str], sizes: list[int], seed: int):
    """Subconjuntos anidados: el de tamano `n` contiene al de tamano `n-1`.

    Anidar importa. Con subconjuntos independientes por tamano, la diferencia
    entre `n` y `n+4` mezclaria el efecto del tamano con el de haber sorteado
    otros activos; anidando, lo unico que cambia entre tamanos consecutivos son
    los activos que se anaden.
    """
    order = list(np.random.default_rng(seed).permutation(tickers))
    return {n: sorted(order[:n]) for n in sizes}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--universe", default="amplio")
    ap.add_argument("--first-year", type=int, default=2006)
    ap.add_argument("--sizes", nargs="+", type=int, default=SIZES)
    ap.add_argument("--draws", type=int, default=5)
    args = ap.parse_args()

    prices = load(args.universe)
    tickers = list(prices.columns)
    years = list(range(args.first_year, 2025))

    print(f"universo base {args.universe}: {len(tickers)} activos, "
          f"{years[0]}-{years[-1]}")
    print(f"tamanos {args.sizes}, {args.draws} extracciones anidadas por tamano")
    print("prediccion declarada: P1 fraccion hacia 1/N CRECE con n; "
          "P2 ventaja del VQA DECRECE con n; P3 nunca supera 0,120")
    print()

    path = Path(f"results/size_sweep_{args.universe}.csv")
    rows, done = [], set()
    if path.exists():
        previous = pd.read_csv(path)
        rows = previous.to_dict("records")
        done = set(previous["clave"])
        print(f"reanudando: {len(done)} corridas ya hechas")

    plan = []
    for draw in range(args.draws):
        subsets = nested_subsets(tickers, args.sizes, seed=draw)
        seed = SEEDS[draw % len(SEEDS)]
        for n in args.sizes:
            plan.append((draw, n, subsets[n], seed))

    total = len(plan) * (1 + len(BASELINES))
    for draw, n, subset, seed in plan:
        window = prices[subset]
        for arm in ["vqa", *BASELINES]:
            key = f"d{draw}_n{n}_{arm}"
            if key in done:
                continue
            fn = (vqa_strategy(seed=seed) if arm == "vqa"
                  else baseline_strategy(arm))
            res = run_years(window, years, fn)
            record = summarise(res, arm)
            record.update({
                "clave": key, "extraccion": draw, "n": n, "brazo": arm,
                "semilla_vqa": seed if arm == "vqa" else np.nan,
                "fraccion_equiponderada": float(np.mean(
                    [equal_weight_fraction(w) for r in res
                     for w in r.weights.values()])),
                "activos": ",".join(subset),
            })
            rows.append(record)
            pd.DataFrame(rows).to_csv(path, index=False)
        print(f"  extraccion {draw} n={n:2d} (semilla {seed}) listo "
              f"[{len(rows)}/{total}]")

    analyse(pd.DataFrame(rows), args.sizes)


def analyse(df: pd.DataFrame, sizes: list[int]):
    from scipy import stats

    vqa = df[df["brazo"] == "vqa"]
    classical = df[df["brazo"] != "equal_weight"]
    classical = classical[classical["brazo"] != "vqa"]

    print()
    print(f"{'n':>3s} {'fraccion 1/N':>13s} {'Sharpe VQA':>11s} "
          f"{'mejor clasico':>14s} {'1/N':>8s} {'VQA-clasico':>12s}")
    summary = []
    for n in sizes:
        f = vqa[vqa["n"] == n]["fraccion_equiponderada"].mean()
        sv = vqa[vqa["n"] == n]["sharpe_agregado"].mean()
        # El mejor clasico se elige DENTRO de cada extraccion y luego se
        # promedia; elegirlo sobre la media favoreceria artificialmente al VQA.
        best, eq = [], []
        for draw in df["extraccion"].unique():
            block = classical[(classical["n"] == n) & (classical["extraccion"] == draw)]
            if len(block):
                best.append(block["sharpe_agregado"].max())
            e = df[(df["n"] == n) & (df["extraccion"] == draw)
                   & (df["brazo"] == "equal_weight")]
            if len(e):
                eq.append(float(e["sharpe_agregado"].iloc[0]))
        sc, se = float(np.mean(best)), float(np.mean(eq))
        summary.append({"n": n, "fraccion": f, "vqa": sv, "clasico": sc,
                        "eq": se, "ventaja": sv - sc})
        print(f"{n:3d} {f:13.4f} {sv:11.4f} {sc:14.4f} {se:8.4f} {sv - sc:+12.4f}")

    s = pd.DataFrame(summary)
    rho_f, p_f = stats.spearmanr(s["n"], s["fraccion"])
    rho_v, p_v = stats.spearmanr(s["n"], s["ventaja"])

    print()
    print("CONTRASTE DE LAS PREDICCIONES DECLARADAS")
    print(f"  P1  fraccion hacia 1/N crece con n : Spearman {rho_f:+.4f} "
          f"(p = {p_f:.4f})  -> {'SE CUMPLE' if rho_f > 0 and p_f < 0.05 else 'no'}")
    print(f"  P2  ventaja del VQA decrece con n  : Spearman {rho_v:+.4f} "
          f"(p = {p_v:.4f})  -> {'SE CUMPLE' if rho_v < 0 and p_v < 0.05 else 'no'}")
    peor = float(s["ventaja"].max())
    print(f"  P3  ventaja nunca supera 0,120     : maxima {peor:+.4f}  "
          f"-> {'SE CUMPLE' if peor < 0.120 else 'NO SE CUMPLE'}")
    print()
    print(f"  tamanos donde el VQA bate al mejor clasico: "
          f"{int((s['ventaja'] > 0).sum())} de {len(s)}")
    print(f"  tamanos donde el VQA bate a 1/N           : "
          f"{int((s['vqa'] > s['eq']).sum())} de {len(s)}")


if __name__ == "__main__":
    main()
