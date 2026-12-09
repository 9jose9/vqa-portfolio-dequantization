"""Two checks from revision R1 that need the monthly series.

`run_final_analysis.py` does not save the series, only their statistics, and
running it again rewrites `results/final_analysis_*.csv`. This script
recomputes the same 45 series with the same code and does NOT touch those
files: it writes two new files and checks that it reproduces what was already
saved.

1. **Block estimator with the full ledger.** The deflated threshold without
   assuming equicorrelation was computed when the ledger had 1,040
   configurations (`logs/final_cruzado_0.log`: 4.0981). Here it is recomputed
   with the current ledger total, same seed and same number of draws. First it
   is checked that the mean correlation reproduces the 0.2721 of the log.
   Output: `results/block_deflation_<count>.json`. The count is in the name so
   that a later ledger does not overwrite the threshold of an earlier one.

2. **Turnover measured against the drifted portfolio.** A reviewer asks that
   the net-return tables use realised turnover (`track_drift=True`) and not
   turnover measured against the previous month's target. At 10 bp the 45 arms
   are recomputed both ways: Sharpe, mean turnover, Ledoit-Wolf test against
   1/N and Holm by universe. With `track_drift=False` it must reproduce
   `results/final_analysis_10bps.csv`; the maximum discrepancy is printed.
   Output: `results/drift_robustness_10bps.csv`.

Whatever comes out is reported. If with realised turnover the set of arms
surviving Holm changes, that goes into the article as it is.

The weights of an arm depend neither on the cost nor on how turnover is
measured, so they are computed once per window and reused across the three
passes.

Usage:
    python scripts/run_revision_checks.py
    python scripts/run_revision_checks.py --quick   # u5 only, writes nothing
"""
from __future__ import annotations

import json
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

from vqaudit.backtest import run_years, summarise  # noqa: E402
from vqaudit.data import first_complete_year, load  # noqa: E402
from vqaudit.deflation import (average_off_diagonal, critical_z,  # noqa: E402
                               empirical_critical_z, empirical_deflated_pvalue,
                               empirical_max_distribution,
                               pairwise_correlation_matrix)
from vqaudit.sharpe_test import sharpe_difference_test  # noqa: E402
from vqaudit.strategies import baseline_strategy, vqa_strategy  # noqa: E402

warnings.filterwarnings("ignore")

UNIVERSOS = ["u5", "u10", "u15", "sectores", "amplio"]
SEMILLAS = [42, 0, 1, 2, 3]
RHO_DEL_LOG = 0.2721


def memoizada(fn):
    """Cache the weights per window. The window determines the weights, so
    reusing them across passes with a different cost gives exactly the same."""
    cache = {}

    def envuelta(window):
        clave = (window.index[0], window.index[-1], len(window))
        if clave not in cache:
            cache[clave] = fn(window)
        return cache[clave]

    return envuelta


def main() -> None:
    rapido = "--quick" in sys.argv
    universos = ["u5"] if rapido else UNIVERSOS
    n_configs = int(json.loads((RAIZ / "results" / "configuration_ledger.json").read_text())["total"])

    dif_0bps, z_0bps, filas = {}, {}, []
    for universo in universos:
        t0 = time.time()
        precios = load(universo)
        anos = list(range(first_complete_year(precios), 2025))
        brazos = {n: memoizada(baseline_strategy(n)) for n in BASELINES}
        brazos.update({f"vqa_seed{s}": memoizada(vqa_strategy(seed=s)) for s in SEMILLAS})

        # --- pass at 0 bp: the series that enter the deflation
        series = {n: dated(run_years(precios, anos, f, cost_bps=0.0)) for n, f in brazos.items()}
        ref = series["equal_weight"].to_numpy()
        for n, s in series.items():
            if n == "equal_weight":
                continue
            lw = sharpe_difference_test(s.to_numpy(), ref, n_boot=1500, block=6)
            dif_0bps[f"{universo}:{n}"] = pd.Series(s.to_numpy() - ref, index=s.index)
            z_0bps[f"{universo}:{n}"] = lw["estadistico"]

        # --- two passes at 10 bp: turnover against the target and against the drift
        for deriva in (False, True):
            res = {n: run_years(precios, anos, f, cost_bps=10.0, track_drift=deriva)
                   for n, f in brazos.items()}
            ref10 = dated(res["equal_weight"]).to_numpy()
            for n, r in res.items():
                resumen = summarise(r, n)
                fila = {"universo": universo, "estrategia": n, "track_drift": deriva,
                        "sharpe": resumen["sharpe_agregado"],
                        "turnover_medio": resumen["turnover_medio"]}
                if n != "equal_weight":
                    lw = sharpe_difference_test(dated(r).to_numpy(), ref10, n_boot=1500, block=6)
                    fila.update(dif_sharpe=lw["diferencia"], z_sharpe=lw["estadistico"],
                                p_ledoit_wolf=lw["p_bootstrap"])
                filas.append(fila)
        print(f"{universo}: {precios.shape[1]} assets, {anos[0]}-{anos[-1]}, "
              f"{time.time() - t0:.0f} s", flush=True)

    df = pd.DataFrame(filas)
    partes = []
    for deriva in (False, True):
        sub = df[(df.track_drift == deriva) & (df.estrategia != "equal_weight")]
        partes.append(add_holm(sub))
        partes.append(df[(df.track_drift == deriva) & (df.estrategia == "equal_weight")])
    df = pd.concat(partes, ignore_index=True)

    # ---------------------------------------------- reproduces what was saved
    previo10 = pd.read_csv(RAIZ / "results" / "final_analysis_10bps.csv")
    previo10 = previo10[previo10.universo.isin(universos)]
    sin = df[(~df.track_drift.astype(bool)) & (df.estrategia != "equal_weight")]
    junto = previo10.merge(sin, on=["universo", "estrategia"], suffixes=("_prev", ""))
    print()
    print("REPRODUCTION of final_analysis_10bps.csv with track_drift=False")
    print("  matched rows:", len(junto), "of", len(previo10))
    print("  max |z - z_prev|:", float((junto.z_sharpe - junto.z_sharpe_prev).abs().max()))
    print("  max |p - p_prev|:", float((junto.p_ledoit_wolf - junto.p_ledoit_wolf_prev).abs().max()))
    print("  Holm identical:", bool((junto.holm_rechaza == junto.holm_rechaza_prev).all()))

    previo0 = pd.read_csv(RAIZ / "results" / "final_analysis_0bps.csv")
    previo0 = previo0[previo0.universo.isin(universos)]
    z_prev = {f"{u}:{e}": z for u, e, z in zip(previo0.universo, previo0.estrategia, previo0.z_sharpe)}
    print("REPRODUCTION of final_analysis_0bps.csv")
    print("  max |z - z_prev|:", max(abs(z_0bps[k] - z_prev[k]) for k in z_0bps))

    # ------------------------------------------------------------- drift
    print()
    print("TURNOVER AGAINST THE DRIFT, 10 bp")
    for deriva in (False, True):
        sub = df[(df.track_drift == deriva) & (df.estrategia != "equal_weight")]
        vivos = sub[sub.holm_rechaza.astype(bool)]
        print(f"  track_drift={deriva}: surviving Holm "
              f"{[(u, e) for u, e in zip(vivos.universo, vivos.estrategia)]}; "
              f"smallest quantum p "
              f"{float(sub[sub.estrategia.str.startswith('vqa')].p_ledoit_wolf.min()):.4f}")
    ancho = df.pivot_table(index=["universo", "estrategia"], columns="track_drift",
                           values=["sharpe", "turnover_medio"])
    print("  max |change in Sharpe|:",
          float((ancho["sharpe"][True] - ancho["sharpe"][False]).abs().max()))
    print(ancho.round(4).to_string())

    if rapido:
        print("--quick mode: no file is written and the blocks are not computed")
        return
    df.to_csv(RAIZ / "results" / "drift_robustness_10bps.csv", index=False)

    # ------------------------------------------------------------ blocks
    corr, _ = pairwise_correlation_matrix(dif_0bps)
    rho = average_off_diagonal(corr)
    mejor = max(z_0bps, key=lambda k: z_0bps[k])
    maximos = empirical_max_distribution(corr, n_configs, n_draws=40_000, seed=0)
    salida = {
        "series": len(dif_0bps),
        "configuraciones": n_configs,
        "correlacion_media": rho,
        "correlacion_media_del_log": RHO_DEL_LOG,
        "mejor_estadistico": {"clave": mejor, "z": z_0bps[mejor]},
        "umbral_equicorrelado_5pct": critical_z(n_configs, rho, 0.05),
        "umbral_bloques_5pct": empirical_critical_z(maximos, 0.05),
        "p_deflactado_bloques": empirical_deflated_pvalue(z_0bps[mejor], maximos),
        "sorteos": 40_000,
        "semilla": 0,
        "bloques_con_1040_del_log": 4.0981,
    }
    (RAIZ / "results" / f"block_deflation_{n_configs}.json").write_text(
        json.dumps(salida, indent=2))
    print()
    print("BLOCK ESTIMATOR")
    print(json.dumps(salida, indent=2))
    assert abs(rho - RHO_DEL_LOG) < 5e-4, "the mean correlation does not reproduce that of the log"


if __name__ == "__main__":
    main()
