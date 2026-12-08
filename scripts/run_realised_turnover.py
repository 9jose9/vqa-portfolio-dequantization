"""Net-of-cost results with realised turnover as the primary measure.

A reviewer asks that the net-return tables charge costs on the turnover a
manager would actually pay, and not on the change between consecutive targets,
which is zero for equal weight by construction. `run_revision_checks.py`
measured the effect as a robustness analysis. This script produces the figures
that replace the 10 bp columns of the article.

Realised turnover is `sum_i |w_i - h_i|`, where `h` is the previous target after
one month of drift, `w_prev (1 + r)` renormalised. Two engine options are
switched on, both off by default so that earlier files remain reproducible:

  - `track_drift=True`: the held portfolio drifts with prices;
  - `carry_over=True`: each year starts from the portfolio the previous one
    ended with, so the January rebalance is charged. The inherited engine
    starts every year from nothing and never charged it.

The only rebalance that costs nothing is the first of the whole backtest, where
there is no earlier portfolio.

Nothing existing is overwritten. Three files are written:

  1. `results/final_analysis_10bps_realised.csv`. The 45 series of the final
     analysis at 10 bp: Sharpe-difference test against 1/N, Holm by universe,
     the paired test on the mean monthly return, and mean turnover under both
     measures. Same tests, seeds and bootstrap settings as
     `run_final_analysis.py`.
  2. `results/secondary_mean_return_realised.csv`. The paired test on the mean
     monthly return, with Holm, on the two samples where the article reports a
     quantum arm that survives it: the 32-asset universe over 2006-2024 and the
     15-asset universe over 2016-2024. Computed at 0 bp, at 10 bp against target
     and at 10 bp realised.
  3. `results/noise_sweep_<universe>_realised.csv`. The noise sweep with mean
     turnover under both measures. Those backtests carry no cost, so Sharpe and
     closeness to 1/N must reproduce `results/noise_sweep_<universe>.csv`.

Before writing, the script checks that it reproduces what is already stored:
`drift_robustness_10bps.csv` with `carry_over=False`, and the noise sweep.

The weights of an arm depend neither on the cost nor on how turnover is
measured, so they are computed once per window and reused.

Usage:
    python scripts/run_realised_turnover.py
    python scripts/run_realised_turnover.py --quick   # u5 only, writes nothing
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

from run_final_analysis import BASELINES, add_holm, dated  # noqa: E402
from run_noise_sweep import LEVELS, noisy_readout_closed  # noqa: E402

from vqaudit.backtest import run_years, summarise  # noqa: E402
from vqaudit.data import first_complete_year, load  # noqa: E402
from vqaudit.sharpe_test import sharpe_difference_test  # noqa: E402
from vqaudit.stats import (holm_bonferroni, paired_test,  # noqa: E402
                           stationary_bootstrap_ci)
from vqaudit.strategies import baseline_strategy, vqa_strategy  # noqa: E402
from vqaudit.weights import equal_weight_fraction  # noqa: E402

warnings.filterwarnings("ignore")

UNIVERSOS = ["u5", "u10", "u15", "sectores", "amplio"]
SEMILLAS = [42, 0, 1, 2, 3]
REALISED = {"cost_bps": 10.0, "track_drift": True, "carry_over": True}
# Samples of the secondary result: universe -> first year. The last is 2024.
SECUNDARIO = {"amplio": 2006, "u15": 2016}


def memoizada(fn):
    """Cache the weights per window; the window determines them."""
    cache = {}

    def envuelta(window):
        clave = (window.index[0], window.index[-1], len(window))
        if clave not in cache:
            cache[clave] = fn(window)
        return cache[clave]

    return envuelta


def turnover_realizado(results) -> float:
    """Mean turnover over every rebalance except the first of the backtest."""
    return float(np.concatenate([r.turnovers for r in results])[1:].mean())


def brazos_del_analisis():
    brazos = {n: memoizada(baseline_strategy(n)) for n in BASELINES}
    brazos.update({f"vqa_seed{s}": memoizada(vqa_strategy(seed=s)) for s in SEMILLAS})
    return brazos


def analisis_final(universos):
    """The 45 series at 10 bp with realised turnover, and the reproduction check."""
    filas, discrepancias = [], []
    previo = pd.read_csv(RAIZ / "results" / "drift_robustness_10bps.csv")
    previo = previo[previo.track_drift.astype(bool)].set_index(["universo", "estrategia"])
    brazos_por_universo = {}

    for universo in universos:
        t0 = time.time()
        precios = load(universo)
        anos = list(range(first_complete_year(precios), 2025))
        brazos = brazos_del_analisis()
        brazos_por_universo[universo] = (precios, brazos)

        # Reproduction of the stored robustness analysis: drift without carry-over.
        for n, f in brazos.items():
            r = run_years(precios, anos, f, cost_bps=10.0, track_drift=True)
            discrepancias.append(abs(summarise(r, n)["sharpe_agregado"]
                                     - previo.loc[(universo, n), "sharpe"]))

        objetivo = {n: run_years(precios, anos, f, cost_bps=10.0) for n, f in brazos.items()}
        real = {n: run_years(precios, anos, f, **REALISED) for n, f in brazos.items()}
        ref = dated(real["equal_weight"]).to_numpy()
        for n, r in real.items():
            valores = dated(r).to_numpy()
            fila = {"universo": universo, "estrategia": n, "meses": len(valores),
                    "sharpe": summarise(r, n)["sharpe_agregado"],
                    "turnover_objetivo": summarise(objetivo[n], n)["turnover_medio"],
                    "turnover_realizado": turnover_realizado(r)}
            if n != "equal_weight":
                lo, hi = stationary_bootstrap_ci(valores - ref, n_boot=3000, block=6.0)
                lw = sharpe_difference_test(valores, ref, n_boot=1500, block=6)
                t = paired_test(valores, ref)
                fila.update(dif_media_mensual=t["diferencia_media"], ic95_lo=lo, ic95_hi=hi,
                            t_media=t["t"], p_media=t["p"],
                            sharpe_1n=lw["sharpe_b"], dif_sharpe=lw["diferencia"],
                            z_sharpe=lw["estadistico"], p_ledoit_wolf=lw["p_bootstrap"])
            filas.append(fila)
        print(f"{universo}: {precios.shape[1]} assets, {anos[0]}-{anos[-1]}, "
              f"{time.time() - t0:.0f} s", flush=True)

    df = pd.DataFrame(filas)
    con_test = add_holm(df[df.estrategia != "equal_weight"])
    df = pd.concat([con_test, df[df.estrategia == "equal_weight"]], ignore_index=True)
    return df, max(discrepancias), brazos_por_universo


def secundario(brazos_por_universo):
    """Paired test on the mean monthly return, with Holm, under three cost settings."""
    medidas = {
        "0bp": {"cost_bps": 0.0},
        "10bp_objetivo": {"cost_bps": 10.0},
        "10bp_realizado": REALISED,
    }
    filas = []
    for universo, primero in SECUNDARIO.items():
        if universo not in brazos_por_universo:
            continue
        precios, brazos = brazos_por_universo[universo]
        anos = list(range(primero, 2025))
        for medida, kw in medidas.items():
            series = {n: np.concatenate([r.monthly_returns for r in run_years(precios, anos, f, **kw)])
                      for n, f in brazos.items()}
            ref = series["equal_weight"]
            detalle = {n: paired_test(s, ref) for n, s in series.items() if n != "equal_weight"}
            holm = holm_bonferroni({n: t["p"] for n, t in detalle.items()})
            for n, t in detalle.items():
                filas.append({"universo": universo, "anos": f"{anos[0]}-{anos[-1]}",
                              "meses": t["n"], "medida": medida, "estrategia": n,
                              "dif_media_mensual": t["diferencia_media"], "t": t["t"],
                              "p": t["p"], "holm_umbral": holm[n]["umbral"],
                              "holm_rechaza": holm[n]["rechaza"]})
    return pd.DataFrame(filas)


def ruido(universo):
    """The noise sweep with turnover under both measures; no cost is charged."""
    previo = pd.read_csv(RAIZ / "results" / f"noise_sweep_{universo}.csv")
    precios = load(universo)
    anos = list(range(2025 - int(previo["anos"].iloc[0]), 2025))
    filas = []
    for p in LEVELS:
        f = memoizada(vqa_strategy(readout=noisy_readout_closed(p)))
        res = run_years(precios, anos, f)
        real = run_years(precios, anos, f, track_drift=True, carry_over=True)
        filas.append({
            "estrategia": f"vqa_p{p:g}", "p": p,
            "sharpe_agregado": summarise(res, "")["sharpe_agregado"],
            "fraccion_equiponderada": float(np.mean(
                [equal_weight_fraction(w) for r in res for w in r.weights.values()])),
            "turnover_objetivo": summarise(res, "")["turnover_medio"],
            "turnover_realizado": turnover_realizado(real),
        })
    f = baseline_strategy("equal_weight")
    res = run_years(precios, anos, f)
    real = run_years(precios, anos, f, track_drift=True, carry_over=True)
    filas.append({"estrategia": "equal_weight", "p": np.nan,
                  "sharpe_agregado": summarise(res, "")["sharpe_agregado"],
                  "fraccion_equiponderada": 1.0,
                  "turnover_objetivo": summarise(res, "")["turnover_medio"],
                  "turnover_realizado": turnover_realizado(real)})
    df = pd.DataFrame(filas)
    df.insert(1, "anos", f"{anos[0]}-{anos[-1]}")
    discrepancia = max(
        np.abs(df["sharpe_agregado"].to_numpy() - previo["sharpe_agregado"].to_numpy()).max(),
        np.abs(df["fraccion_equiponderada"].to_numpy()
               - previo["fraccion_equiponderada"].to_numpy()).max(),
        np.abs(df["turnover_objetivo"].to_numpy() - previo["turnover_medio"].to_numpy()).max())
    return df, discrepancia


def main() -> None:
    rapido = "--quick" in sys.argv
    universos = ["u5"] if rapido else UNIVERSOS

    df, discrepancia, brazos_por_universo = analisis_final(universos)
    print()
    print("REPRODUCTION of drift_robustness_10bps.csv (drift, no carry-over)")
    print(f"  max |Sharpe - stored|: {discrepancia:.2e}")

    print()
    print("FINAL ANALYSIS AT 10 bp, REALISED TURNOVER")
    con_test = df[df.estrategia != "equal_weight"]
    for universo in universos:
        bloque = con_test[con_test.universo == universo].sort_values("p_ledoit_wolf")
        cuanticos = bloque[bloque.estrategia.str.startswith("vqa")]
        clasicos = bloque[~bloque.estrategia.str.startswith("vqa")]
        ew = df[(df.universo == universo) & (df.estrategia == "equal_weight")].iloc[0]
        print(f"  {universo:9s} rejections {int(bloque.holm_rechaza.sum())} "
              f"{sorted(bloque[bloque.holm_rechaza].estrategia)} | "
              f"smallest quantum p {cuanticos.p_ledoit_wolf.min():.4f} | "
              f"smallest classical p {clasicos.p_ledoit_wolf.iloc[0]:.4f} "
              f"({clasicos.estrategia.iloc[0]}) | "
              f"1/N turnover {ew.turnover_realizado:.4f}")

    sec = secundario(brazos_por_universo)
    if len(sec):
        print()
        print("SECONDARY: paired test on the mean monthly return, arms that reject under Holm")
        print(sec[sec.holm_rechaza].to_string(index=False, float_format=lambda v: f"{v:.4f}"))
        print("  seed 42 of each sample:")
        print(sec[sec.estrategia == "vqa_seed42"].to_string(
            index=False, float_format=lambda v: f"{v:.4f}"))

    ruidos = {}
    for universo in ([] if rapido else ["sectores", "amplio"]):
        ruidos[universo], d = ruido(universo)
        print()
        print(f"NOISE SWEEP, {universo}: max discrepancy with the stored file {d:.2e}")
        print(ruidos[universo].to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    if rapido:
        print()
        print("(--quick: nothing written)")
        return

    df.to_csv(RAIZ / "results" / "final_analysis_10bps_realised.csv", index=False)
    sec.to_csv(RAIZ / "results" / "secondary_mean_return_realised.csv", index=False)
    for universo, tabla in ruidos.items():
        tabla.to_csv(RAIZ / "results" / f"noise_sweep_{universo}_realised.csv", index=False)
    print()
    print("written results/final_analysis_10bps_realised.csv, "
          "results/secondary_mean_return_realised.csv and "
          "results/noise_sweep_<universe>_realised.csv")


if __name__ == "__main__":
    main()
