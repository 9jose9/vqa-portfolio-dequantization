"""Escapar de la forma cerrada, sirve de algo?

La objecion previsible al resultado analitico es que la identidad
<Z_k> = prod cos vale para el ansatz de una capa del articulo, y que un circuito
mas profundo o con otra topologia de entrelazamiento no la cumple. Es cierto. La
pregunta es si deja de cumplirla para algo.

Se barren capas y entrelazadores simulando el circuito de verdad, y se comparan
contra dos controles clasicos con el mismo optimizador, el mismo presupuesto y
el mismo numero de parametros. Si ningun circuito bate a los controles, la
profundidad no compra nada, y el argumento general --que la salida son n numeros
sobre el simplex-- queda respaldado empiricamente ademas de estructuralmente.
"""
from __future__ import annotations

import argparse
import warnings

from pathlib import Path

import pandas as pd

from vqaudit.ansatz import classical_cosine, classical_tanh
from vqaudit.backtest import run_years, summarise
from vqaudit.data import load
from vqaudit.strategies import (baseline_strategy, fast_layered_vqa_strategy,
                                vqa_strategy)

warnings.filterwarnings("ignore")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--universe", default="u10")
    ap.add_argument("--layers", nargs="+", type=int, default=[1, 2, 3])
    ap.add_argument("--entanglers", nargs="+", default=["chain", "ring", "none"])
    ap.add_argument("--first-year", type=int, default=2019)
    ap.add_argument("--last-year", type=int, default=2024)
    args = ap.parse_args()

    prices = load(args.universe)
    years = list(range(args.first_year, args.last_year + 1))
    print(f"universo {args.universe} ({prices.shape[1]} activos), anos {years[0]}-{years[-1]}")
    print("los circuitos se simulan; los controles comparten optimizador y presupuesto")
    print()

    arms = {}
    for layers in args.layers:
        for entangler in args.entanglers:
            arms[f"vqc_L{layers}_{entangler}"] = fast_layered_vqa_strategy(layers, entangler)
    arms["control_coseno"] = vqa_strategy(readout=classical_cosine)
    arms["control_tanh"] = vqa_strategy(readout=classical_tanh)
    arms["equal_weight"] = baseline_strategy("equal_weight")
    arms["max_sharpe"] = baseline_strategy("max_sharpe")

    # Se guarda DESPUES DE CADA configuracion, no al final. Simular circuitos
    # cuesta del orden de una hora por configuracion, y una version que solo
    # escribiese al terminar obligaria a tirar todo el trabajo hecho si hubiera
    # que interrumpirla. Ya paso una vez.
    path = Path(f"results/ansatz_sweep_{args.universe}.csv")
    done = set()
    rows = []
    if path.exists():
        previous = pd.read_csv(path)
        rows = previous.to_dict("records")
        done = set(previous["estrategia"])
        print(f"  reanudando: {len(done)} configuraciones ya hechas")

    for name, fn in arms.items():
        if name in done:
            continue
        rows.append(summarise(run_years(prices, years, fn), name))
        pd.DataFrame(rows).to_csv(path, index=False)
        print(f"  {name:22s} listo y guardado")

    df = pd.DataFrame(rows).sort_values("sharpe_agregado", ascending=False)
    print()
    print(
        df[["estrategia", "retorno_medio_anual", "sharpe_agregado",
            "turnover_medio"]].to_string(index=False,
                                         float_format=lambda v: f"{v:9.4f}")
    )

    pick = lambda prefix: df[df["estrategia"].str.startswith(prefix)]["sharpe_agregado"].max()
    print()
    print(f"mejor circuito        : {pick('vqc'):.4f}")
    print(f"mejor control clasico : {pick('control'):.4f}")
    print(f"equiponderada         : {pick('equal_weight'):.4f}")


if __name__ == "__main__":
    main()
