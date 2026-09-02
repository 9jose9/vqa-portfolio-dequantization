"""H1 con el contraste que el plan exige, no con la tabla cruda.

El barrido de ansatz sobre el universo limpio dejo `vqc_L2_chain` en 0,8883 y el
mejor control clasico, `control_tanh`, en 0,8491. Impreso asi, sin error tipico y
con una sola semilla por celda, ese par de numeros se lee como una ventaja del
circuito. El criterio de falsacion 1 de `ANALYSIS_PLAN.md` pide dos cosas mas:

    "Algun circuito supera de forma CONSISTENTE a AMBOS controles clasicos con
     presupuesto y parametros igualados, SOBREVIVIENDO A HOLM-BONFERRONI."

Aqui se contrastan las dos. Cinco semillas por brazo, emparejadas: el circuito y
los controles arrancan del mismo `seed`, ven el mismo presupuesto y tienen el
mismo numero de parametros por capa. Para cada semilla se contrasta el circuito
contra cada control con Ledoit-Wolf sobre las series mensuales, y se corrige la
familia entera con Holm.

La referencia que hace falsable el resultado no es cero, es el ruido de
inicializacion: en la seccion 9 cinco semillas del VQA sobre este mismo universo
abrian 0,045 de Sharpe. Si la ventaja del circuito sobre su control es menor que
eso, no es una ventaja del circuito.
"""
from __future__ import annotations

import argparse
import warnings

from pathlib import Path

import numpy as np
import pandas as pd

from vqaudit.ansatz import classical_cosine, classical_tanh
from vqaudit.backtest import run_years, summarise
from vqaudit.data import first_complete_year, load
from vqaudit.sharpe_test import sharpe_difference_test
from vqaudit.stats import holm_bonferroni
from vqaudit.strategies import (baseline_strategy, fast_layered_vqa_strategy,
                                vqa_strategy)

warnings.filterwarnings("ignore")

CIRCUIT = "vqc_L2_chain"
CONTROLS = ("control_coseno", "control_tanh")


def build(arm: str, seed: int):
    if arm == CIRCUIT:
        return fast_layered_vqa_strategy(2, "chain", seed=seed)
    if arm == "control_coseno":
        return vqa_strategy(readout=classical_cosine, seed=seed)
    if arm == "control_tanh":
        return vqa_strategy(readout=classical_tanh, seed=seed)
    raise ValueError(arm)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--universe", default="sectores")
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 0, 1, 2, 3])
    ap.add_argument("--first-year", type=int, default=None)
    args = ap.parse_args()

    prices = load(args.universe)
    first = args.first_year or first_complete_year(prices)
    years = list(range(first, 2025))

    print(f"universo {args.universe}: {prices.shape[1]} activos, "
          f"anos {years[0]}-{years[-1]}")
    print(f"circuito {CIRCUIT} contra {' y '.join(CONTROLS)}, "
          f"semillas {args.seeds}")
    print()

    # Guardado incremental: son quince backtests y el circuito de dos capas
    # cuesta del orden de un cuarto de hora cada uno.
    csv_path = Path(f"results/h1_runs_{args.universe}.csv")
    npz_path = Path(f"results/h1_series_{args.universe}.npz")
    rows, series = [], {}
    if csv_path.exists() and npz_path.exists():
        rows = pd.read_csv(csv_path).to_dict("records")
        series = {k: v for k, v in np.load(npz_path).items()}
        print(f"reanudando: {len(rows)} corridas ya hechas")

    plan = [(arm, seed) for arm in (CIRCUIT, *CONTROLS) for seed in args.seeds]
    plan.append(("equal_weight", -1))          # referencia, no depende de semilla

    for arm, seed in plan:
        key = f"{arm}_s{seed}" if seed >= 0 else arm
        if key in series:
            continue
        fn = baseline_strategy("equal_weight") if arm == "equal_weight" \
            else build(arm, seed)
        res = run_years(prices, years, fn)
        record = summarise(res, key)
        record["brazo"], record["semilla"] = arm, seed
        rows.append(record)
        series[key] = np.concatenate([r.monthly_returns for r in res])
        pd.DataFrame(rows).to_csv(csv_path, index=False)
        np.savez(npz_path, **series)
        print(f"  {key:24s} Sharpe {record['sharpe_agregado']:.4f}")

    df = pd.DataFrame(rows)

    # ------------------------------------------------ dispersion por semilla
    print()
    print("DISPERSION ENTRE SEMILLAS")
    print(f"{'brazo':16s} {'media':>8s} {'sd':>8s} {'min':>8s} {'max':>8s} {'rango':>8s}")
    spread = {}
    for arm in (CIRCUIT, *CONTROLS):
        block = df[df["brazo"] == arm]["sharpe_agregado"]
        spread[arm] = float(block.max() - block.min())
        print(f"{arm:16s} {block.mean():8.4f} {block.std(ddof=1):8.4f} "
              f"{block.min():8.4f} {block.max():8.4f} {spread[arm]:8.4f}")

    # ------------------------------------------------ contraste emparejado
    print()
    print("CONTRASTE EMPAREJADO POR SEMILLA (Ledoit-Wolf), circuito menos control")
    pvals, detail = {}, {}
    for control in CONTROLS:
        for seed in args.seeds:
            a, b = series[f"{CIRCUIT}_s{seed}"], series[f"{control}_s{seed}"]
            lw = sharpe_difference_test(a, b, n_boot=2000, block=6)
            name = f"{control}_s{seed}"
            pvals[name] = lw["p_bootstrap"]
            detail[name] = lw

    corrected = holm_bonferroni(pvals)
    print(f"{'comparacion':24s} {'dif Sharpe':>11s} {'z':>8s} {'p':>8s} "
          f"{'umbral':>8s}  Holm")
    wins = 0
    for name in sorted(corrected, key=lambda k: corrected[k]["p"]):
        lw, c = detail[name], corrected[name]
        favourable = lw["diferencia"] > 0 and c["rechaza"]
        wins += int(favourable)
        print(f"{name:24s} {lw['diferencia']:+11.4f} {lw['estadistico']:8.3f} "
              f"{c['p']:8.4f} {c['umbral']:8.5f}  "
              f"{'SI' if c['rechaza'] else 'no'}")

    # ------------------------------------------------ veredicto
    diffs = [detail[f"{c}_s{s}"]["diferencia"]
             for c in CONTROLS for s in args.seeds]
    noise_floor = max(spread.values())

    print()
    print("VEREDICTO SOBRE H1")
    print(f"  comparaciones favorables al circuito y con Holm : {wins} de {len(pvals)}")
    print(f"  el circuito gana en signo en                    : "
          f"{sum(d > 0 for d in diffs)} de {len(diffs)}")
    print(f"  ventaja media sobre los controles               : {np.mean(diffs):+.4f}")
    print(f"  mayor rango entre semillas de un mismo brazo    : {noise_floor:.4f}")
    print(f"  la ventaja supera al ruido de inicializacion    : "
          f"{bool(abs(np.mean(diffs)) > noise_floor)}")
    print()
    if wins == len(pvals):
        print("  H1 FALSADA segun el criterio 1 del plan: el circuito supera a")
        print("  ambos controles en todas las semillas y sobrevive a Holm.")
    elif wins:
        print(f"  H1 NO falsada: la ventaja no es consistente ({wins} de "
              f"{len(pvals)} comparaciones).")
    else:
        print("  H1 NO falsada: ninguna comparacion sobrevive a Holm.")

    df.to_csv(csv_path, index=False)


if __name__ == "__main__":
    main()
