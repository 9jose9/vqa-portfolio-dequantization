"""Decompose the training gap into representation and optimisation.

Pre-specified in PRESPECIFICATION_REACHABLE_OPTIMUM.md. Do not run before that
file is in a commit: its commit is the timestamp.

For each of the forty windows of `results/reachability_windows_sectores.csv`
(same construction, same moment estimator) it computes:

  C*  optimal cost over the whole simplex, by a convex program;
  R*  optimal cost over the reachable set, by enumeration of sign patterns and
      a convex program in each (`vqaudit.reach_optimum`);
  T   cost reached by training the circuit: the best of 25 Nelder-Mead restarts
      already stored, and the audited configuration (100 Adam steps at 0.01
      from `randn`) with the five declared seeds.

and from these

  representation gap = R* - C*   (>= 0, does not depend on any optimiser)
  optimisation gap   = T  - R*   (>= 0, depends on the optimiser)

Usage:
    python scripts/run_reachable_optimum.py
    python scripts/run_reachable_optimum.py --quick   # two windows, writes nothing
"""
from __future__ import annotations

import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ))
sys.path.insert(0, str(RAIZ / "scripts"))

from run_reachability import ventanas  # noqa: E402

from vqaudit.ansatz import paper_closed_form  # noqa: E402
from vqaudit.data import load  # noqa: E402
from vqaudit.optimise import optimise  # noqa: E402
from vqaudit.reach import feasible_interval  # noqa: E402
from vqaudit.reach_optimum import optimo_alcanzable, optimo_simplex  # noqa: E402

warnings.filterwarnings("ignore")

UNIVERSO = "sectores"
N_VENTANAS = 40
SEMILLAS = (42, 0, 1, 2, 3)
TOLERANCIAS = (1e-12, 1e-9, 1e-6, 1e-3)
IGUALDAD = 1e-6          # two costs are considered equal below this


def _alcanzable_con(pesos: np.ndarray, tol: float) -> bool:
    """`is_reachable` with the classification tolerance as a parameter."""
    lo, hi = feasible_interval(pesos)
    return bool(lo <= hi + tol)


def main() -> None:
    previo = pd.read_csv(RAIZ / "results" / f"reachability_windows_{UNIVERSO}.csv")
    precios = load(UNIVERSO)
    n = precios.shape[1]
    vs = ventanas(precios, N_VENTANAS)
    assert len(vs) == len(previo), "the windows do not match those already stored"

    filas = []
    rapido = "--quick" in sys.argv
    for k, (etiqueta, mu, cov) in enumerate(vs):
        assert etiqueta == previo.fin[k]
        if rapido and k >= 2:
            break
        t0 = time.time()
        fila = {"ventana": k, "fin": etiqueta,
                "coste_control_nm": previo.coste_control[k],
                "coste_circuito_nm": previo.coste_circuito[k]}
        if mu.max() <= 0:
            fila["excluida_sin_retorno_positivo"] = True
            filas.append(fila)
            continue
        fila["excluida_sin_retorno_positivo"] = False

        simplex = optimo_simplex(mu, cov)
        alcanz = optimo_alcanzable(mu, cov)
        otro = optimo_alcanzable(mu, cov, solver="OSQP")
        fila["coste_simplex"] = simplex.coste
        fila["coste_alcanzable"] = alcanz.coste
        fila["coste_alcanzable_osqp"] = otro.coste
        fila["piezas_factibles"] = alcanz.piezas_factibles
        fila["patron"] = "".join("+" if s > 0 else "-" for s in alcanz.patron)
        fila["activos_en_optimo_alcanzable"] = int((alcanz.pesos > 1e-6).sum())
        fila["activos_en_optimo_simplex"] = int((simplex.pesos > 1e-6).sum())
        fila["l1_entre_optimos"] = float(np.abs(alcanz.pesos - simplex.pesos).sum())

        auditados = [optimise(paper_closed_form, n, mu, cov, budget=100,
                              stepsize=0.01, seed=s).final_cost for s in SEMILLAS]
        for s, c in zip(SEMILLAS, auditados):
            fila[f"coste_auditado_s{s}"] = c

        fila["brecha_representacion"] = alcanz.coste - simplex.coste
        fila["brecha_busqueda_nm"] = previo.coste_circuito[k] - alcanz.coste
        fila["brecha_optimizacion_auditada"] = float(np.mean(auditados)) - alcanz.coste
        for tol in TOLERANCIAS:
            fila[f"alcanzable_tol_{tol:g}"] = _alcanzable_con(simplex.pesos, tol)
        filas.append(fila)
        print(f"  window {k:2d} {etiqueta}  repr {fila['brecha_representacion']:+.6f}"
              f"  NM search {fila['brecha_busqueda_nm']:+.2e}"
              f"  audited optim {fila['brecha_optimizacion_auditada']:+.6f}"
              f"  ({time.time() - t0:.0f} s)", flush=True)

    df = pd.DataFrame(filas)
    salida = RAIZ / "results" / f"reachable_optimum_{UNIVERSO}.csv"
    if rapido:
        print("--quick mode: no file is written")
        return
    df.to_csv(salida, index=False)
    ok = df[~df.excluida_sin_retorno_positivo]

    print()
    print(f"written {salida}; windows analysed {len(ok)} of {len(df)}")
    print("H-A  the search finds the reachable optimum (|T_NM - R*| <= 1e-6):",
          int((ok.brecha_busqueda_nm.abs() <= IGUALDAD).sum()), "of", len(ok),
          " max", float(ok.brecha_busqueda_nm.abs().max()))
    fuera = ok[ok.brecha_representacion > IGUALDAD]
    print("H-B  with the audited configuration, optimisation > representation:",
          int((fuera.brecha_optimizacion_auditada > fuera.brecha_representacion).sum()),
          "of", len(fuera), "windows with a positive representation gap")
    print("     medians: representation", float(ok.brecha_representacion.median()),
          " audited optimisation", float(ok.brecha_optimizacion_auditada.median()))
    print("     agreement between solvers, max:",
          float((ok.coste_alcanzable - ok.coste_alcanzable_osqp).abs().max()))
    print("     bounds respected (R* >= C*, T >= R*):",
          bool((ok.brecha_representacion >= -IGUALDAD).all()),
          bool((ok.brecha_busqueda_nm >= -IGUALDAD).all()))
    for tol in TOLERANCIAS:
        print(f"     reachable with tolerance {tol:g}:", int(ok[f"alcanzable_tol_{tol:g}"].sum()))


if __name__ == "__main__":
    main()
