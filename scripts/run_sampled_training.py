"""Training under sampling noise, on the backtest.

Specified in `PRESPECIFICATION_SAMPLED_TRAINING.md` before it was run. The
finite-shot analysis (`run_finite_shots.py`) sampled the readout with angles
trained on exact expectation values. Here the optimiser sees sampled values as
well: the gradient is taken with the parameter-shift rule from `2n + 1` readout
estimates of `S` shots each, and the trained circuit is read from `S` fresh
shots. Adam, its budget, its step size and its initialisation are those of the
audited configuration.

Design: 2 universes x 2 depolarising levels x 2 shot levels x 16 repetitions,
128 backtests. The references, trained exactly and read exactly or from `S`
shots, are taken from `results/finite_shots_<universe>.csv`.

Before the sweep, the backtest trained with the shift rule on exact readouts is
checked against the exact reference.

Output: `results/sampled_training_<universe>.csv`.

Usage:
    python scripts/run_sampled_training.py
    python scripts/run_sampled_training.py --quick   # sector, three years, writes nothing
    python scripts/run_sampled_training.py --workers 4   # same figures, in parallel
"""
from __future__ import annotations

import multiprocessing
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ))

from vqaudit.backtest import run_years, summarise  # noqa: E402
from vqaudit.baselines import annual_moments  # noqa: E402
from vqaudit.data import load  # noqa: E402
from vqaudit.noise import contracted_closed_form  # noqa: E402
from vqaudit.optimise import optimise  # noqa: E402
from vqaudit.shots import (exact_readout_batch, optimise_with_shift_rule,  # noqa: E402
                           sample_readout_batch)
from vqaudit.weights import equal_weight_fraction, expvals_to_weights  # noqa: E402

warnings.filterwarnings("ignore")

UNIVERSOS = ["sectores", "amplio"]
RUIDOS = [0.0, 0.40]
DISPAROS = [1024, 4096]
REPETICIONES = 16
SEMILLA_BASE = 2027
COLUMNAS = ["fraccion_equiponderada", "turnover_realizado", "sharpe_agregado"]


def momentos(window):
    return annual_moments(window.pct_change().dropna().to_numpy(), shrink=False)


def medir(precios, anos, pesos_fn):
    """One backtest: Sharpe, closeness to 1/N and realised turnover."""
    res = run_years(precios, anos, pesos_fn, track_drift=True, carry_over=True)
    return {
        "sharpe_agregado": summarise(res, "")["sharpe_agregado"],
        "fraccion_equiponderada": float(np.mean(
            [equal_weight_fraction(w) for r in res for w in r.weights.values()])),
        "turnover_realizado": float(np.concatenate([r.turnovers for r in res])[1:].mean()),
    }


def pesos_exactos(p: float):
    """Weights of the configuration trained and read exactly. Cached per window."""
    cache = {}

    def pesos(window):
        clave = (window.index[0], window.index[-1], len(window))
        if clave not in cache:
            mu, cov = momentos(window)
            theta = optimise(lambda t: contracted_closed_form(t, p), window.shape[1],
                             mu, cov, budget=100, stepsize=0.01, seed=42).theta
            cache[clave] = expvals_to_weights(contracted_closed_form(theta, p))
        return cache[clave]

    return pesos


def anos_de(universo: str, rapido: bool) -> list[int]:
    previo = pd.read_csv(RAIZ / "results" / f"finite_shots_{universo}.csv")
    primero, ultimo = (int(a) for a in previo["anos"].iloc[0].split("-"))
    anos = list(range(primero, ultimo + 1))
    return anos[-3:] if rapido else anos


def celda(tarea) -> dict:
    """One backtest trained and read from sampled values. The generator depends
    only on the cell, so the result does not depend on how cells are scheduled."""
    universo, iu, ip, p, disparos, r, rapido = tarea
    precios = load(universo)
    exactos = pesos_exactos(p)
    rng = np.random.default_rng([SEMILLA_BASE, iu, ip, disparos, r])
    distancias = []

    def entrenado(window):
        mu, cov = momentos(window)
        estimar = lambda t: sample_readout_batch(t, disparos, rng, p)  # noqa: E731
        theta = optimise_with_shift_rule(estimar, window.shape[1], mu, cov)
        w = expvals_to_weights(estimar(theta)[0])
        distancias.append(float(np.abs(w - exactos(window)).sum()))
        return w, False

    medida = medir(precios, anos_de(universo, rapido), entrenado)
    return {"estrategia": "entrenado_muestreado", "p": p, "disparos": disparos,
            "repeticion": r, "l1_a_exacto": float(np.mean(distancias)), **medida}


def comprobacion(tarea) -> float:
    """The shift rule on exact readouts must reproduce the exact reference."""
    universo, p = tarea
    previo = pd.read_csv(RAIZ / "results" / f"finite_shots_{universo}.csv")
    guardado = previo[(previo.estrategia == "exacto") & np.isclose(previo.p, p)].iloc[0]

    def desplazamiento_exacto(window):
        mu, cov = momentos(window)
        theta = optimise_with_shift_rule(lambda t: exact_readout_batch(t, p),
                                         window.shape[1], mu, cov)
        return expvals_to_weights(exact_readout_batch(theta, p)[0]), False

    medida = medir(load(universo), anos_de(universo, False), desplazamiento_exacto)
    return max(abs(medida[c] - guardado[c]) for c in COLUMNAS)


def barrer(universo: str, iu: int, rapido: bool, pool) -> tuple[pd.DataFrame, float]:
    repeticiones = 2 if rapido else REPETICIONES
    t0 = time.time()
    discrepancia = 0.0 if rapido else max(pool.map(comprobacion, [(universo, p) for p in RUIDOS]))
    tareas = [(universo, iu, ip, p, disparos, r, rapido)
              for ip, p in enumerate(RUIDOS) for disparos in DISPAROS
              for r in range(repeticiones)]
    filas = []
    for k, fila in enumerate(pool.imap(celda, tareas), 1):
        filas.append(fila)
        print(f"{universo}: {k}/{len(tareas)} backtests, {time.time() - t0:.0f} s", flush=True)
    df = pd.DataFrame(filas)
    anos = anos_de(universo, rapido)
    df.insert(1, "anos", f"{anos[0]}-{anos[-1]}")
    return df, discrepancia


def predicciones(universo: str, df: pd.DataFrame) -> None:
    previo = pd.read_csv(RAIZ / "results" / f"finite_shots_{universo}.csv")
    exacto = previo[previo.estrategia == "exacto"].set_index("p")
    lectura = (previo[previo.estrategia == "muestreado"]
               .groupby(["p", "disparos"])[COLUMNAS].mean())
    medias = df.groupby(["p", "disparos"])[COLUMNAS + ["l1_a_exacto"]].mean()
    print()
    print(f"PREDICTIONS, {universo}")
    print(medias.round(4).to_string())
    fuerte = medias.loc[0.40]
    print("  1. p = 0.40: closeness >= 0.90 at both shot levels:",
          bool((fuerte.fraccion_equiponderada >= 0.90).all()),
          fuerte.fraccion_equiponderada.round(4).tolist())
    comparacion = {(p, s): (round(medias.loc[(p, s), "turnover_realizado"], 4),
                            round(lectura.loc[(p, s), "turnover_realizado"], 4))
                   for p in RUIDOS for s in DISPAROS}
    print("  2. turnover not below the readout-only reference in every cell:",
          all(a >= b for a, b in ((medias.loc[k, "turnover_realizado"],
                                   lectura.loc[k, "turnover_realizado"]) for k in comparacion)),
          comparacion)
    print("  3. turnover lower at 4,096 than at 1,024 shots at each noise level:",
          {p: bool(medias.loc[(p, 4096), "turnover_realizado"]
                   < medias.loc[(p, 1024), "turnover_realizado"]) for p in RUIDOS})
    desvio = (fuerte.sharpe_agregado - exacto.loc[0.40, "sharpe_agregado"]).abs()
    print("  4. p = 0.40: Sharpe within 0.02 of exact at both shot levels:",
          bool((desvio < 0.02).all()), desvio.round(4).tolist(),
          "exact", round(exacto.loc[0.40, "sharpe_agregado"], 4))
    print("  no prediction, p = 0: Sharpe", medias.loc[0.0].sharpe_agregado.round(4).tolist(),
          "exact", round(exacto.loc[0.0, "sharpe_agregado"], 4))


def main() -> None:
    rapido = "--quick" in sys.argv
    procesos = int(sys.argv[sys.argv.index("--workers") + 1]) if "--workers" in sys.argv else 1
    pool = multiprocessing.Pool(procesos)
    for iu, universo in enumerate(UNIVERSOS[:1] if rapido else UNIVERSOS):
        df, discrepancia = barrer(universo, iu, rapido, pool)
        if rapido:
            print(df.groupby(["p", "disparos"])[COLUMNAS + ["l1_a_exacto"]].mean().round(4))
            print("--quick mode: no file is written")
            continue
        print(f"{universo}: shift rule on exact readouts against the exact reference, "
              f"max discrepancy {discrepancia:.2e}")
        df.to_csv(RAIZ / "results" / f"sampled_training_{universo}.csv", index=False)
        predicciones(universo, df)


if __name__ == "__main__":
    main()
