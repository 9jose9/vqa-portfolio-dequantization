"""Tabla de alcanzabilidad y el contraste alcance-frente-a-condicionamiento.

Dos salidas, que son las dos afirmaciones nuevas del articulo:

1. `results/reachability_fraction.csv` --- que fraccion del simplex alcanza la
   lectura, por dos rutas de calculo independientes.

2. `results/reachability_windows_<universo>.csv` --- ventana a ventana, si el optimo del
   control clasico cae dentro del conjunto alcanzable del circuito y cual es la
   brecha de coste de entrenamiento. Es el contraste que separa el ALCANCE del
   CONDICIONAMIENTO: si la brecha apareciera tambien donde el optimo si es
   alcanzable, la explicacion seria de dinamica de optimizacion. No aparece.

Uso:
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

import pandas as pd  # noqa: F811  (ya importado arriba; explicito para windows)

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
        # La ruta de malla no sirve para estimar fracciones de orden 1e-5: se
        # usa solo donde hay senal suficiente, y como validacion cruzada.
        fila["fraccion_malla"] = (
            reachable_fraction_bruteforce(n, draws_malla, seed=0, n_grid=60_000)
            if n <= 7 else float("nan"))
        filas.append(fila)
        print(f"  n={n:3d}  {frac:.3e}  IC95 [{lo:.2e}, {hi:.2e}]"
              f"  malla {fila['fraccion_malla']:.3e}", flush=True)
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
    """MISMA construccion que `scripts/run_effort_sweep.py`.

    Importa: `load()` devuelve precios DIARIOS. Tomar `n` filas seguidas da una
    ventana de `n` dias de mercado, no de `n` meses, y anualizar por 12 en lugar
    de por 252 seria incoherente con el resto del articulo. Aqui se reutiliza la
    ventana rodante de cinco anos del motor y `annual_moments`, para que este
    contraste hable del mismo problema de estimacion que la seccion de esfuerzo.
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

        # Si el optimo ES alcanzable pero el circuito no lo ha encontrado, la
        # causa candidata es la busqueda y no la geometria. Se le dan mas
        # reinicios ANTES de contarlo como excepcion, porque de lo contrario un
        # fallo del optimizador se leeria como un fallo de alcance.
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
        print(f"  ventana {k:3d}  brecha {filas[-1]['brecha']:+.6f}"
              f"  alcanzable {alcanzable}", flush=True)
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

    print("FRACCION DEL SIMPLEX ALCANZABLE")
    fr = tabla_fracciones(args.sorteos, args.sorteos_malla)
    fr.to_csv(salida / "reachability_fraction.csv", index=False)

    print()
    print(f"ALCANCE FRENTE A CONDICIONAMIENTO, universo {args.universo}")
    vt = tabla_ventanas(args.universo, args.ventanas, args.reinicios,
                        args.reinicios_rescate)
    vt.to_csv(salida / f"reachability_windows_{args.universo}.csv", index=False)

    cero = vt["brecha"] < 1e-9
    tabla = [[int((vt.alcanzable & cero).sum()), int((vt.alcanzable & ~cero).sum())],
             [int((~vt.alcanzable & cero).sum()), int((~vt.alcanzable & ~cero).sum())]]
    print()
    print("                brecha=0  brecha>0")
    print(f"  alcanzable      {tabla[0][0]:>6d}    {tabla[0][1]:>6d}")
    print(f"  no alcanzable   {tabla[1][0]:>6d}    {tabla[1][1]:>6d}")
    print(f"  Fisher exacto (bilateral): p = {fisher_exact(tabla)[1]:.3e}")
    print(f"  ventanas rescatadas con {args.reinicios_rescate} reinicios: "
          f"{int(vt.rescatada_con_mas_reinicios.sum())}")


if __name__ == "__main__":
    main()
