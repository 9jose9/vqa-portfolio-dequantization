"""Reachability table and the reach-versus-conditioning test.

Two outputs, which are the two new claims of the article:

1. `results/reachability_fraction.csv` --- what fraction of the simplex the
   readout reaches, by two independent computation routes.

2. `results/reachability_windows_<universe>.csv` --- window by window, whether
   the optimum of the classical control falls inside the reachable set of the
   circuit and what the training-cost gap is. It is the test that separates
   REACH from CONDITIONING: if the gap also appeared where the optimum is
   reachable, the explanation would be one of optimisation dynamics. It does
   not appear.

Usage:
    python scripts/run_reachability.py --universo sectores --ventanas 40
"""
from __future__ import annotations

import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import fisher_exact

import pandas as pd  # noqa: F811  (already imported above; explicit for windows)

from vqaudit.ansatz import classical_cosine, paper_closed_form
from vqaudit.baselines import annual_moments
from vqaudit.data import load
from vqaudit.optimise import negative_sharpe
from vqaudit.reach import (feasible_interval, is_reachable, reachable_fraction,
                           reachable_fraction_bruteforce)
from vqaudit.weights import expvals_to_weights

warnings.filterwarnings("ignore")

TAMANOS = [3, 4, 5, 6, 7, 8, 9, 10, 12, 15, 32]


def tabla_fracciones(draws: int, draws_malla: int) -> pd.DataFrame:
    filas = []
    for n in TAMANOS:
        frac, lo, hi = reachable_fraction(n, draws, seed=0)
        fila = {"n": n, "sorteos": draws, "fraccion": frac,
                "ic95_lo": lo, "ic95_hi": hi}
        # The grid route is no use for estimating fractions of order 1e-5: it
        # is used only where there is enough signal, and as a cross-check.
        fila["fraccion_malla"] = (
            reachable_fraction_bruteforce(n, draws_malla, seed=0, n_grid=60_000)
            if n <= 7 else float("nan"))
        filas.append(fila)
        print(f"  n={n:3d}  {frac:.3e}  95% CI [{lo:.2e}, {hi:.2e}]"
              f"  grid {fila['fraccion_malla']:.3e}", flush=True)
    return pd.DataFrame(filas)


def _mejor(readout, mu, cov, n, reinicios):
    mejor, pesos = np.inf, None
    for s in range(reinicios):
        t0 = np.random.default_rng(s).normal(size=n)
        res = minimize(
            lambda t: negative_sharpe(expvals_to_weights(readout(t)), mu, cov),
            t0, method="Nelder-Mead",
            options={"maxiter": 20000, "fatol": 1e-13, "xatol": 1e-11})
        if res.fun < mejor:
            mejor, pesos = res.fun, expvals_to_weights(readout(res.x))
    return mejor, pesos


def ventanas(precios, n_ventanas: int, anos: int = 5):
    """SAME construction as `scripts/run_effort_sweep.py`.

    It matters: `load()` returns DAILY prices. Taking `n` consecutive rows gives
    a window of `n` market days, not `n` months, and annualising by 12 instead
    of 252 would be inconsistent with the rest of the article. Here the engine's
    rolling five-year window and `annual_moments` are reused, so that this test
    addresses the same estimation problem as the effort section.
    """
    primera = precios.index[0] + pd.DateOffset(years=anos)
    fechas = pd.date_range(primera, precios.index[-1], periods=n_ventanas)
    salida = []
    for fin in fechas:
        bloque = precios.loc[fin - pd.DateOffset(years=anos):fin]
        rets = bloque.pct_change().dropna()
        if len(rets) < 30:
            continue
        mu, cov = annual_moments(rets.to_numpy(), shrink=False)
        salida.append((fin.strftime("%Y-%m"), mu, cov))
    return salida


def tabla_ventanas(universo: str, n_ventanas: int, reinicios: int,
                   reinicios_rescate: int) -> pd.DataFrame:
    precios = load(universo)
    n = precios.shape[1]

    filas = []
    for k, (etiqueta, mu, cov) in enumerate(ventanas(precios, n_ventanas)):
        coste_ctrl, pesos_ctrl = _mejor(classical_cosine, mu, cov, n, reinicios)
        coste_circ, _ = _mejor(paper_closed_form, mu, cov, n, reinicios)
        lo, hi = feasible_interval(pesos_ctrl)
        alcanzable = is_reachable(pesos_ctrl)

        # If the optimum IS reachable but the circuit has not found it, the
        # candidate cause is the search and not the geometry. It is given more
        # restarts BEFORE being counted as an exception, because otherwise an
        # optimiser failure would be read as a reach failure.
        rescatada = False
        if alcanzable and coste_circ - coste_ctrl > 1e-9:
            coste_circ, _ = _mejor(paper_closed_form, mu, cov, n,
                                   reinicios_rescate)
            rescatada = True

        filas.append({
            "ventana": k, "fin": etiqueta,
            "coste_control": coste_ctrl, "coste_circuito": coste_circ,
            "brecha": coste_circ - coste_ctrl,
            "alcanzable": alcanzable, "margen": hi - lo,
            "rescatada_con_mas_reinicios": rescatada,
        })
        print(f"  window {k:3d}  gap {filas[-1]['brecha']:+.6f}"
              f"  reachable {alcanzable}", flush=True)
    return pd.DataFrame(filas)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--universo", default="sectores")
    ap.add_argument("--ventanas", type=int, default=40)
    ap.add_argument("--sorteos", type=int, default=2_000_000)
    ap.add_argument("--sorteos-malla", type=int, default=2_000)
    ap.add_argument("--reinicios", type=int, default=25)
    ap.add_argument("--reinicios-rescate", type=int, default=250)
    args = ap.parse_args()

    salida = Path("results")
    salida.mkdir(exist_ok=True)

    print("REACHABLE FRACTION OF THE SIMPLEX")
    fr = tabla_fracciones(args.sorteos, args.sorteos_malla)
    fr.to_csv(salida / "reachability_fraction.csv", index=False)

    print()
    print(f"REACH VERSUS CONDITIONING, universe {args.universo}")
    vt = tabla_ventanas(args.universo, args.ventanas, args.reinicios,
                        args.reinicios_rescate)
    vt.to_csv(salida / f"reachability_windows_{args.universo}.csv", index=False)

    cero = vt["brecha"] < 1e-9
    tabla = [[int((vt.alcanzable & cero).sum()), int((vt.alcanzable & ~cero).sum())],
             [int((~vt.alcanzable & cero).sum()), int((~vt.alcanzable & ~cero).sum())]]
    print()
    print("                  gap=0     gap>0")
    print(f"  reachable       {tabla[0][0]:>6d}    {tabla[0][1]:>6d}")
    print(f"  not reachable   {tabla[1][0]:>6d}    {tabla[1][1]:>6d}")
    print(f"  Fisher exact (two-sided): p = {fisher_exact(tabla)[1]:.3e}")
    print(f"  windows rescued with {args.reinicios_rescate} restarts: "
          f"{int(vt.rescatada_con_mas_reinicios.sum())}")


if __name__ == "__main__":
    main()
