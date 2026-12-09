"""Finite sampling of the readout, on the backtest.

Specified in `PRESPECIFICATION_FINITE_SHOTS.md` before it was run. The noise
sweep shows that depolarising noise moves the portfolio toward 1/N while the
Sharpe ratio changes little; every figure there uses exact expectation values.
Here the readout is estimated from a finite number of shots, with the angles
trained on the exact readout as in `run_noise_sweep.py`, and the question is
whether the movement toward 1/N and the low turnover survive.

Sampling is exact and needs no simulator (`vqaudit/shots.py`). Training under
sampling noise is not studied.

Design: 2 universes x 3 depolarising levels x 4 shot levels x 16 repetitions,
384 backtests. The angles depend only on the window and on the depolarising
level, so they are trained once and reused by every repetition.

Before the sweep, the backtest with exact expectation values is checked against
`results/noise_sweep_<universe>.csv`.

Output: `results/finite_shots_<universe>.csv`.

Usage:
    python scripts/run_finite_shots.py
    python scripts/run_finite_shots.py --quick   # sector, three years, writes nothing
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

from vqaudit.backtest import run_years, summarise  # noqa: E402
from vqaudit.baselines import annual_moments  # noqa: E402
from vqaudit.data import load  # noqa: E402
from vqaudit.noise import contracted_closed_form  # noqa: E402
from vqaudit.optimise import optimise  # noqa: E402
from vqaudit.shots import sample_readout  # noqa: E402
from vqaudit.strategies import baseline_strategy  # noqa: E402
from vqaudit.weights import equal_weight_fraction, expvals_to_weights  # noqa: E402

warnings.filterwarnings("ignore")

UNIVERSOS = ["sectores", "amplio"]
RUIDOS = [0.0, 0.05, 0.40]
DISPAROS = [256, 1024, 4096, 16384]
REPETICIONES = 16
SEMILLA_BASE = 2026


def angulos_por_ventana(p: float):
    """Angles of the audited configuration, trained on the exact readout at
    depolarising level `p`. Cached per window."""
    cache = {}

    def angulos(window):
        clave = (window.index[0], window.index[-1], len(window))
        if clave not in cache:
            rets = window.pct_change().dropna()
            mu, cov = annual_moments(rets.to_numpy(), shrink=False)
            cache[clave] = optimise(lambda t: contracted_closed_form(t, p), window.shape[1],
                                    mu, cov, budget=100, stepsize=0.01, seed=42).theta
        return cache[clave]

    return angulos


def medir(precios, anos, pesos_fn):
    """One backtest: Sharpe, closeness to 1/N and realised turnover."""
    res = run_years(precios, anos, pesos_fn, track_drift=True, carry_over=True)
    return {
        "sharpe_agregado": summarise(res, "")["sharpe_agregado"],
        "fraccion_equiponderada": float(np.mean(
            [equal_weight_fraction(w) for r in res for w in r.weights.values()])),
        "turnover_realizado": float(np.concatenate([r.turnovers for r in res])[1:].mean()),
    }


def barrer(universo: str, iu: int, rapido: bool) -> tuple[pd.DataFrame, float]:
    previo = pd.read_csv(RAIZ / "results" / f"noise_sweep_{universo}.csv")
    precios = load(universo)
    anos = list(range(2025 - int(previo["anos"].iloc[0]), 2025))
    if rapido:
        anos = anos[-3:]
    repeticiones = 2 if rapido else REPETICIONES

    filas = [{"estrategia": "equal_weight", "p": np.nan, "disparos": np.nan,
              "repeticion": np.nan, "l1_a_exacto": np.nan,
              **medir(precios, anos, baseline_strategy("equal_weight"))}]
    discrepancia = 0.0
    for ip, p in enumerate(RUIDOS):
        t0 = time.time()
        angulos = angulos_por_ventana(p)

        def exacto(window, p=p, angulos=angulos):
            return expvals_to_weights(contracted_closed_form(angulos(window), p)), False

        fila = {"estrategia": "exacto", "p": p, "disparos": np.nan, "repeticion": np.nan,
                "l1_a_exacto": 0.0, **medir(precios, anos, exacto)}
        filas.append(fila)
        if not rapido:
            guardado = previo[np.isclose(previo["p"], p)].iloc[0]
            discrepancia = max(
                discrepancia,
                abs(fila["sharpe_agregado"] - guardado["sharpe_agregado"]),
                abs(fila["fraccion_equiponderada"] - guardado["fraccion_equiponderada"]))

        for disparos in DISPAROS:
            for r in range(repeticiones):
                rng = np.random.default_rng([SEMILLA_BASE, iu, ip, disparos, r])
                distancias = []

                def muestreado(window, p=p, angulos=angulos, rng=rng, distancias=distancias,
                               disparos=disparos):
                    theta = angulos(window)
                    w = expvals_to_weights(sample_readout(theta, disparos, rng, p))
                    w_exacto = expvals_to_weights(contracted_closed_form(theta, p))
                    distancias.append(float(np.abs(w - w_exacto).sum()))
                    return w, False

                medida = medir(precios, anos, muestreado)
                filas.append({"estrategia": "muestreado", "p": p, "disparos": disparos,
                              "repeticion": r, "l1_a_exacto": float(np.mean(distancias)),
                              **medida})
        print(f"{universo}: p = {p:g} done, {time.time() - t0:.0f} s", flush=True)

    df = pd.DataFrame(filas)
    df.insert(1, "anos", f"{anos[0]}-{anos[-1]}")
    return df, discrepancia


def resumir(df: pd.DataFrame) -> pd.DataFrame:
    m = df[df.estrategia == "muestreado"]
    columnas = ["fraccion_equiponderada", "turnover_realizado", "sharpe_agregado", "l1_a_exacto"]
    media = m.groupby(["p", "disparos"])[columnas].mean()
    desv = m.groupby(["p", "disparos"])[columnas[:3]].std(ddof=1).add_suffix("_sd")
    return media.join(desv)


def predicciones(df: pd.DataFrame) -> None:
    ex = df[df.estrategia == "exacto"].set_index("p")
    ew = df[df.estrategia == "equal_weight"].iloc[0]
    r = resumir(df)
    frac0 = r.loc[0.0, "fraccion_equiponderada"]
    frac4 = r.loc[0.40, "fraccion_equiponderada"]
    print(f"  1. p = 0: closeness never above exact + 0.005: "
          f"{bool((frac0 <= ex.loc[0.0, 'fraccion_equiponderada'] + 0.005).all())} "
          f"(exact {ex.loc[0.0, 'fraccion_equiponderada']:.4f}; "
          f"sampled {' '.join(f'{v:.4f}' for v in frac0)})")
    print(f"  2. p = 0.40: closeness below exact at every level: "
          f"{bool((frac4 < ex.loc[0.40, 'fraccion_equiponderada']).all())}; "
          f"increasing with shots: {bool(np.all(np.diff(frac4.to_numpy()) > 0))} "
          f"(exact {ex.loc[0.40, 'fraccion_equiponderada']:.4f}; "
          f"sampled {' '.join(f'{v:.4f}' for v in frac4)})")
    cae = {p: bool(np.all(np.diff(r.loc[p, "turnover_realizado"].to_numpy()) < 0))
           for p in RUIDOS}
    t4 = r.loc[0.40, "turnover_realizado"]
    print(f"  3. turnover falls with shots at each noise level: {cae}; "
          f"at p = 0.40 above equal weight ({ew.turnover_realizado:.4f}) at every level: "
          f"{bool((t4 > ew.turnover_realizado).all())} "
          f"(sampled {' '.join(f'{v:.4f}' for v in t4)})")
    dentro = {}
    for p in RUIDOS:
        d = (r.loc[p, "sharpe_agregado"].loc[[4096, 16384]] - ex.loc[p, "sharpe_agregado"]).abs()
        dentro[p] = (bool((d < 0.02).all()), round(float(d.max()), 4))
    print(f"  4. Sharpe within 0.02 of exact at 4,096 and 16,384 shots: {dentro}")


def main() -> None:
    rapido = "--quick" in sys.argv
    for iu, universo in enumerate(UNIVERSOS):
        if rapido and universo != "sectores":
            continue
        df, discrepancia = barrer(universo, iu, rapido)
        print()
        print(f"UNIVERSE {universo}, {df['anos'].iloc[0]}")
        if not rapido:
            print(f"  reproduction of noise_sweep_{universo}.csv with exact expectation "
                  f"values: max discrepancy {discrepancia:.2e}")
        print(df[df.estrategia != "muestreado"].drop(columns=["disparos", "repeticion"])
              .to_string(index=False, float_format=lambda v: f"{v:.4f}"))
        print(resumir(df).to_string(float_format=lambda v: f"{v:.4f}"))
        if rapido:
            print("(--quick: nothing written, predictions not judged)")
            continue
        print("PREDICTIONS")
        predicciones(df)
        df.to_csv(RAIZ / "results" / f"finite_shots_{universo}.csv", index=False)
        print(f"written results/finite_shots_{universo}.csv")
        print()


if __name__ == "__main__":
    main()
