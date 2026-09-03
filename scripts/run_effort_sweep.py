"""Etapa 1: cuanto se puede exprimir el circuito, y su control con el mismo trato.

Pre-especificado en `ANALYSIS_PLAN.md`, seccion «Pre-especificacion del barrido
de esfuerzo». Contrasta P1, la entrenabilidad.

Aqui **no hay backtest**. Se mide unicamente el **coste de entrenamiento** que
alcanza cada configuracion sobre doce ventanas fijas del universo sectorial. Eso
basta para responder la pregunta que estaba abierta: con las mejores condiciones
para cada uno, cuanto ajusta el circuito frente a su control clasico emparejado.

Y basta por una razon que conviene tener presente: si el circuito **ni siquiera
ajusta mejor el objetivo** que un control con los mismos parametros y el mismo
computo, entonces no hay ventaja de entrenabilidad que discutir, y la unica via
que le quedaria seria un sesgo inductivo que ayude fuera de muestra sin ayudar
dentro. Esa posibilidad se contrasta en la etapa 2, que ya esta declarada.
"""
from __future__ import annotations

import argparse
import itertools
import warnings

from pathlib import Path

import numpy as np
import pandas as pd

from vqaudit.ansatz import classical_cosine, classical_tanh, paper_closed_form
from vqaudit.baselines import annual_moments
from vqaudit.data import load
from vqaudit.optimisers import optimise_with

warnings.filterwarnings("ignore")

ARMS = {
    "vqc_L1_chain": paper_closed_form,
    "control_coseno": classical_cosine,
    "control_tanh": classical_tanh,
}

# (optimizador, paso). Nelder-Mead no usa paso.
METHODS = [("adam", 0.003), ("adam", 0.01), ("adam", 0.03), ("adam", 0.1),
           ("spsa", 0.05), ("spsa", 0.2), ("nelder_mead", np.nan)]
BUDGETS = [200, 2000, 20000]
INITS = ["randn", "small", "uniform"]
RESTARTS = [1, 8]


def windows(prices, n_windows: int, window_years: int = 5):
    """Ventanas de entrenamiento repartidas por todo el periodo.

    Se toman equiespaciadas y no aleatorias para que el conjunto sea el mismo en
    cualquier reejecucion y no haya que declarar otra semilla.
    """
    first = prices.index[0] + pd.DateOffset(years=window_years)
    last = prices.index[-1]
    dates = pd.date_range(first, last, periods=n_windows)
    out = []
    for end in dates:
        block = prices.loc[end - pd.DateOffset(years=window_years):end]
        rets = block.pct_change().dropna()
        if len(rets) < 30:
            continue
        mu, cov = annual_moments(rets.to_numpy(), shrink=False)
        out.append((end.strftime("%Y-%m"), mu, cov))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--universe", default="sectores")
    ap.add_argument("--n-windows", type=int, default=12)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    prices = load(args.universe)
    n = prices.shape[1]
    wins = windows(prices, args.n_windows)

    grid = list(itertools.product(ARMS, METHODS, BUDGETS, INITS, RESTARTS))
    print(f"universo {args.universe}: {n} activos, {len(wins)} ventanas")
    print(f"rejilla: {len(grid)} configuraciones x {len(wins)} ventanas = "
          f"{len(grid) * len(wins)} optimizaciones")
    print("presupuesto en EVALUACIONES; los cien pasos del articulo son "
          f"{1 + 100 * (2 * n + 1)}")
    print()

    path = Path(f"results/effort_sweep_{args.universe}.csv")
    rows, done = [], set()
    if path.exists():
        previous = pd.read_csv(path)
        rows = previous.to_dict("records")
        done = set(previous["clave"])
        print(f"reanudando: {len(done)} configuraciones ya hechas")

    for i, (arm, (method, step), budget, init, restarts) in enumerate(grid):
        key = f"{arm}|{method}|{step}|{budget}|{init}|{restarts}"
        if key in done:
            continue
        costs, evals = [], []
        for label, mu, cov in wins:
            out = optimise_with(ARMS[arm], n, mu, cov, optimiser=method,
                                budget_evals=budget,
                                stepsize=0.01 if np.isnan(step) else step,
                                init=init, restarts=restarts, seed=args.seed)
            costs.append(float(out.cost_history.min()))
            evals.append(out.n_evaluations)
        rows.append({
            "clave": key, "brazo": arm, "optimizador": method, "paso": step,
            "presupuesto": budget, "inicializacion": init, "reinicios": restarts,
            "coste_medio": float(np.mean(costs)),
            "coste_sd": float(np.std(costs, ddof=1)),
            "evaluaciones_medias": float(np.mean(evals)),
        })
        pd.DataFrame(rows).to_csv(path, index=False)
        if (i + 1) % 20 == 0:
            print(f"  {len(rows)}/{len(grid)}")

    analyse(pd.DataFrame(rows))


def analyse(df: pd.DataFrame):
    print()
    print("MEJOR CONFIGURACION DE CADA BRAZO, por coste de entrenamiento medio")
    print("(el coste es -Sharpe en la ventana, asi que MENOR es mejor)")
    print()
    best = {}
    for arm, block in df.groupby("brazo"):
        row = block.loc[block["coste_medio"].idxmin()]
        best[arm] = row
        print(f"{arm:16s} coste {row['coste_medio']:+.4f}  "
              f"{row['optimizador']}/{row['paso']}  "
              f"presupuesto {int(row['presupuesto'])}  "
              f"init {row['inicializacion']}  reinicios {int(row['reinicios'])}")

    circuit = best.get("vqc_L1_chain")
    controls = [best[a] for a in best if a.startswith("control")]
    if circuit is None or not controls:
        return
    best_control = min(controls, key=lambda r: r["coste_medio"])

    print()
    print("CONTRASTE DE P1 (entrenabilidad)")
    delta = float(circuit["coste_medio"] - best_control["coste_medio"])
    print(f"  mejor circuito : {circuit['coste_medio']:+.6f}")
    print(f"  mejor control  : {best_control['coste_medio']:+.6f} "
          f"({best_control['brazo']})")
    print(f"  diferencia     : {delta:+.6f}  "
          f"({'el circuito ajusta MEJOR' if delta < 0 else 'el control ajusta mejor o igual'})")
    print()
    print(f"  P1 se cumple (el circuito NO entrena mejor): {delta >= 0}")

    print()
    print("De donde sale la mejora, si la hay: coste del brazo por optimizador")
    pivot = df.pivot_table(index="optimizador", columns="brazo",
                           values="coste_medio", aggfunc="min")
    print(pivot.to_string(float_format=lambda v: f"{v:+.4f}"))

    print()
    print("Y el efecto del arranque caliente en 1/N, a igualdad de lo demas")
    warm = df.pivot_table(index="inicializacion", columns="brazo",
                          values="coste_medio", aggfunc="min")
    print(warm.to_string(float_format=lambda v: f"{v:+.4f}"))


if __name__ == "__main__":
    main()
