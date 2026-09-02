"""El ruido de hardware, medido sobre el backtest y no solo sobre sorteos.

`vqaudit/noise.py` deriva que un canal despolarizante contrae `<Z>` por un factor
uniforme, y que el mapa de pesos convierte esa contraccion en un desplazamiento
hacia 1/N. `tests/test_noise.py` lo contrasta sobre sorteos aleatorios de theta y
contra el simulador de matriz densidad, de modo que la parte analitica esta
cerrada.

Lo que no estaba medido es la consecuencia que le importa a un revisor: **que le
pasa al resultado fuera de muestra**. Sobre sorteos aleatorios no hay optimizador
ni datos; aqui el optimizador ve la lectura ruidosa y opera sobre ventanas reales,
que es la situacion de un experimento en hardware.

La prediccion, declarada antes de correr:

  (a) la fraccion del camino hacia 1/N crece monotonamente con `p` y tiende a uno;
  (b) el Sharpe converge al de la equiponderada, por arriba o por abajo;
  (c) el turnover cae hacia cero, porque una cartera que tiende a 1/N deja de
      moverse entre rebalanceos.

Y la consecuencia que se quiere dejar escrita es (b) leida al reves: en hardware
ruidoso el metodo **no se degrada hacia el azar sino hacia una cartera razonable**,
de modo que un resultado aceptable en hardware es compatible con que el circuito
haya dejado de aportar nada. Es la trampa que el modulo anuncia, aqui cuantificada.
"""
from __future__ import annotations

import argparse
import warnings

import numpy as np
import pandas as pd

from vqaudit.backtest import run_years, summarise
from vqaudit.data import first_complete_year, load
from vqaudit.noise import contracted_closed_form, depolarising_contraction
from vqaudit.strategies import baseline_strategy, vqa_strategy
from vqaudit.weights import equal_weight_fraction

warnings.filterwarnings("ignore")

# Niveles de despolarizacion por rotacion. El extremo superior no pretende ser
# realista: esta para ver la convergencia completa, que es lo que hace falsable
# la prediccion. Los niveles bajos --0,005 a 0,02-- son el orden de magnitud de
# la fidelidad de puerta de un qubit en hardware superconductor actual.
LEVELS = [0.0, 0.005, 0.01, 0.02, 0.05, 0.10, 0.20, 0.40]


def noisy_readout_closed(p: float):
    """Lectura de una capa con el ruido ya incorporado en forma cerrada.

    Se usa la forma cerrada contraida y no `noisy_readout`, que simula la matriz
    densidad: `tests/test_noise.py` demuestra que coinciden a 1e-10, y la cerrada
    cuesta lo mismo que la limpia. Simular la matriz densidad en cada paso de
    Adam de cada mes de veintiun anos no aportaria una cifra distinta.
    """
    return lambda theta: contracted_closed_form(theta, p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--universe", default="sectores")
    ap.add_argument("--levels", nargs="+", type=float, default=LEVELS)
    ap.add_argument("--first-year", type=int, default=None)
    ap.add_argument("--last-year", type=int, default=2024)
    args = ap.parse_args()

    prices = load(args.universe)
    first = args.first_year or first_complete_year(prices)
    years = list(range(first, args.last_year + 1))

    print(f"universo {args.universe}: {prices.shape[1]} activos, "
          f"anos {years[0]}-{years[-1]}")
    print("el optimizador ve la lectura ruidosa, como en hardware")
    print()

    rows = []
    for p in args.levels:
        res = run_years(prices, years, vqa_strategy(readout=noisy_readout_closed(p)))
        record = summarise(res, f"vqa_p{p:g}")
        record["p"] = p
        record["contraccion"] = depolarising_contraction(p)
        record["fraccion_equiponderada"] = float(
            np.mean([equal_weight_fraction(w) for r in res for w in r.weights.values()])
        )
        rows.append(record)
        print(f"  p = {p:<6g} contraccion {record['contraccion']:.4f}  "
              f"fraccion hacia 1/N {record['fraccion_equiponderada']:.4f}  "
              f"Sharpe {record['sharpe_agregado']:.4f}")

    res = run_years(prices, years, baseline_strategy("equal_weight"))
    reference = summarise(res, "equal_weight")
    reference["p"] = np.nan
    reference["contraccion"] = np.nan
    reference["fraccion_equiponderada"] = 1.0
    rows.append(reference)

    df = pd.DataFrame(rows)
    df.to_csv(f"results/noise_sweep_{args.universe}.csv", index=False)

    print()
    print(df[["estrategia", "retorno_medio_anual", "sharpe_agregado",
              "turnover_medio", "fraccion_equiponderada"]].to_string(
        index=False, float_format=lambda v: f"{v:9.4f}"))

    sweep = df[df["p"].notna()].sort_values("p")
    frac = sweep["fraccion_equiponderada"].to_numpy()
    sharpe = sweep["sharpe_agregado"].to_numpy()
    turnover = sweep["turnover_medio"].to_numpy()
    sharpe_1n = float(reference["sharpe_agregado"])

    print()
    print("(a) la cartera se acerca a 1/N al crecer el ruido")
    print(f"    fraccion : {' -> '.join(f'{v:.3f}' for v in frac)}")
    print(f"    monotona creciente: {bool(np.all(np.diff(frac) >= -1e-9))}")
    print()
    print("(b) y su Sharpe converge al de la equiponderada")
    gap = np.abs(sharpe - sharpe_1n)
    print(f"    Sharpe   : {' -> '.join(f'{v:.3f}' for v in sharpe)}")
    print(f"    1/N vale : {sharpe_1n:.4f}")
    print(f"    distancia: {' -> '.join(f'{v:.3f}' for v in gap)}")
    print(f"    la distancia final es menor que la inicial: {bool(gap[-1] < gap[0])}")
    print()
    print("(c) y el turnover cae hacia cero")
    print(f"    turnover : {' -> '.join(f'{v:.3f}' for v in turnover)}")
    print(f"    monotona decreciente: {bool(np.all(np.diff(turnover) <= 1e-9))}")

    # El punto que se quiere dejar escrito, con numeros en vez de con adjetivos.
    print()
    realistic = sweep[sweep["p"].between(0.005, 0.02)]
    if len(realistic):
        print("A niveles de ruido de hardware actual (p de 0,005 a 0,02):")
        for _, r in realistic.iterrows():
            print(f"    p = {r['p']:<6g} Sharpe {r['sharpe_agregado']:.4f} "
                  f"frente a {sharpe_1n:.4f} de 1/N, "
                  f"fraccion hacia 1/N {r['fraccion_equiponderada']:.4f}")


if __name__ == "__main__":
    main()
