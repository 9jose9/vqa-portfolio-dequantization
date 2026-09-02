"""Por que el orden alfabetico gana en el universo amplio.

En los universos pequenos el orden alfabetico era irrelevante: percentil 41 y 36
de la distribucion por permutacion. En el universo amplio bate a las doscientas
permutaciones aleatorias, percentil 100, p = 0.005. Hace falta explicar la
diferencia, y hay una explicacion contrastable.

Los tickers del universo amplio **codifican la clase de activo en su nombre**:
los ETF de pais de iShares empiezan todos por `EW`, los sectoriales de SPDR por
`XL`. Ordenar alfabeticamente los agrupa por clase sin que nadie lo decida. Y el
mapa de lectura selecciona **bloques contiguos**, de modo que sobre un orden
agrupado puede apostar por clases enteras, mientras que sobre un orden aleatorio
sus bloques mezclan paises con sectores.

Si eso es lo que ocurre, la prediccion es nitida:

    agrupado a proposito  >=  alfabetico  >  aleatorio  >  intercalado

Y si se cumple, la conclusion es que el rendimiento del metodo lo determina si
la convencion de nombres del proveedor de datos codifica estructura util. No el
circuito.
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

warnings.filterwarnings("ignore")

# Clases del universo amplio, por construccion del ticker.
CLASSES = {
    "pais": lambda t: t.startswith("EW") or t == "EZU",
    "amplio": lambda t: t in ("IWM", "QQQ", "SPY"),
    "sector": lambda t: t.startswith("XL"),
}


def classify(tickers):
    out = {}
    for t in tickers:
        for name, test in CLASSES.items():
            if test(t):
                out[t] = name
                break
        else:
            out[t] = "otro"
    return out


def grouped_order(tickers):
    """Agrupado por clase a proposito. Deberia igualar al alfabetico."""
    labels = classify(tickers)
    return sorted(tickers, key=lambda t: (labels[t], t))


def interleaved_order(tickers, seed=0):
    """Intercalado: cada posicion consecutiva de una clase distinta.

    Es el peor caso para un selector de bloques: ningun tramo contiguo
    corresponde a una clase.
    """
    labels = classify(tickers)
    buckets = {}
    for t in tickers:
        buckets.setdefault(labels[t], []).append(t)
    rng = np.random.default_rng(seed)
    for values in buckets.values():
        rng.shuffle(values)

    out, keys = [], sorted(buckets)
    while any(buckets[k] for k in keys):
        for k in keys:
            if buckets[k]:
                out.append(buckets[k].pop())
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--universe", default="amplio")
    ap.add_argument("--first-year", type=int, default=2006)
    ap.add_argument("--n-random", type=int, default=40)
    args = ap.parse_args()

    prices = load(args.universe)
    tickers = list(prices.columns)
    years = list(range(args.first_year, 2025))
    labels = classify(tickers)

    print(f"universo {args.universe}: {len(tickers)} activos, {years[0]}-{years[-1]}")
    counts = pd.Series(labels).value_counts().to_dict()
    print(f"clases: {counts}")
    print()
    print(f"alfabetico : {tickers}")
    grouped = grouped_order(tickers)
    inter = interleaved_order(tickers)
    print(f"agrupado   : {grouped}")
    print(f"intercalado: {inter}")
    print()

    def evaluate(order, label):
        if label == "equal_weight":
            return summarise(run_years(prices, years, baseline_strategy("equal_weight")),
                             label)
        res = run_years(prices[order], years, vqa_strategy())
        record = summarise(res, label)
        record["orden"] = ",".join(order)
        return record

    # El plan entero se construye ANTES de evaluar nada, y de una sola pasada del
    # generador, para que `aleatorio_k` designe el mismo orden se reanude o no.
    # Si las permutaciones se sortearan dentro del bucle, saltarse las ya hechas
    # desplazaria el generador y los rotulos dejarian de corresponderse.
    rng = np.random.default_rng(7)
    plan = [(tickers, "alfabetico"), (grouped, "agrupado"), (inter, "intercalado")]
    plan += [(list(rng.permutation(tickers)), f"aleatorio_{k}")
             for k in range(args.n_random)]
    plan.append((tickers, "equal_weight"))

    # Se guarda DESPUES DE CADA evaluacion, como en `run_ansatz_sweep`. Son
    # cuarenta y cuatro backtests de treinta y dos activos, media hora larga, y
    # escribir solo al final significa perderlo todo ante cualquier interrupcion.
    path = Path(f"results/ordering_mechanism_{args.universe}.csv")
    rows, done = [], set()
    if path.exists():
        previous = pd.read_csv(path)
        rows = previous.to_dict("records")
        done = set(previous["estrategia"])
        print(f"reanudando: {len(done)} de {len(plan)} ordenes ya evaluados")

    for order, label in plan:
        if label in done:
            continue
        rows.append(evaluate(order, label))
        pd.DataFrame(rows).to_csv(path, index=False)

    df = pd.DataFrame(rows)

    fixed = df[df["estrategia"].isin(
        ["alfabetico", "agrupado", "intercalado", "equal_weight"])]
    rand = df[df["estrategia"].str.startswith("aleatorio")]

    print(f"{'orden':14s} {'retorno':>9s} {'Sharpe':>9s}")
    for _, r in fixed.iterrows():
        print(f"{r['estrategia']:14s} {r['retorno_medio_anual']*100:9.2f} "
              f"{r['sharpe_agregado']:9.4f}")
    print(f"{'aleatorio':14s} {rand['retorno_medio_anual'].mean()*100:9.2f} "
          f"{rand['sharpe_agregado'].mean():9.4f}   "
          f"(sd {rand['sharpe_agregado'].std(ddof=1):.4f}, n={len(rand)})")

    print()
    order_ok = (
        float(fixed.loc[fixed["estrategia"] == "agrupado", "sharpe_agregado"].iloc[0])
        > rand["sharpe_agregado"].mean()
        > float(fixed.loc[fixed["estrategia"] == "intercalado", "sharpe_agregado"].iloc[0])
    )
    print(f"prediccion agrupado > aleatorio > intercalado: {order_ok}")


if __name__ == "__main__":
    main()
