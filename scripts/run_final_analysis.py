"""Inferencia corregida, sobre la metrica declarada y con la busqueda contabilizada.

Reune los tres arreglos que faltaban en el analisis principal:

  2. **Dependencia serial.** La serie de diferencias mensuales frente a 1/N tiene
     autocorrelaciones de 0.16 a 0.23, de modo que un intervalo iid es demasiado
     estrecho. Se usa bootstrap estacionario de bloques.

  3. **Metrica declarada.** El plan fija el Sharpe agregado como primaria, asi
     que se contrasta el Sharpe y no solo el retorno medio, con Ledoit-Wolf.

  4. **Contabilidad de la busqueda.** Holm controla dentro de una familia
     declarada; no controla haber evaluado universos, semillas, presupuestos,
     ansatze, entrelazadores, costes y permutaciones sobre los mismos meses. Se
     deflacta el mejor resultado por el maximo esperado por azar, con la
     correlacion entre configuraciones estimada de sus propias series.
"""
from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from vqaudit.backtest import run_years
from vqaudit.data import first_complete_year, load
from vqaudit.deflation import (average_off_diagonal, critical_z, deflated_pvalue,
                               effective_trials, empirical_critical_z,
                               empirical_deflated_pvalue,
                               empirical_max_distribution,
                               pairwise_correlation_matrix)
from vqaudit.sharpe_test import sharpe_difference_test
from vqaudit.stats import holm_by_family, paired_test, stationary_bootstrap_ci
from vqaudit.strategies import baseline_strategy, vqa_strategy

warnings.filterwarnings("ignore")

BASELINES = ["equal_weight", "max_sharpe", "min_variance", "risk_parity", "inverse_vol"]


def dated(results):
    """Serie mensual con su indice de fechas.

    Hace falta para alinear universos que empiezan en anos distintos. Sin fechas
    las series solo se pueden apilar si miden lo mismo, que es justo lo que
    rompia la deflacion cruzada.
    """
    parts = [
        pd.Series(r.monthly_returns,
                  index=pd.date_range(f"{r.year}-01-01",
                                      periods=len(r.monthly_returns), freq="MS"))
        for r in results
    ]
    return pd.concat(parts)


def collect(prices, years, seeds, cost_bps):
    series = {}
    for name in BASELINES:
        res = run_years(prices, years, baseline_strategy(name), cost_bps=cost_bps)
        series[name] = dated(res)
    for s in seeds:
        res = run_years(prices, years, vqa_strategy(seed=s), cost_bps=cost_bps)
        series[f"vqa_seed{s}"] = dated(res)
    return series


def add_holm(df, level: float = 0.05):
    """Anade la correccion de Holm por universo sobre `p_ledoit_wolf`.

    Se recalcula sobre la tabla entera cada vez, de modo que el fichero refleje
    siempre la correccion correcta para las familias que contiene.
    """
    families = {
        universe: dict(zip(block["estrategia"], block["p_ledoit_wolf"]))
        for universe, block in df.groupby("universo")
    }
    corrected = holm_by_family(families, level)
    df = df.copy()
    df["holm_umbral"] = [corrected[u][e]["umbral"]
                         for u, e in zip(df["universo"], df["estrategia"])]
    df["holm_rechaza"] = [corrected[u][e]["rechaza"]
                          for u, e in zip(df["universo"], df["estrategia"])]
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--level", type=float, default=0.05)
    ap.add_argument("--universes", nargs="+", default=["u5", "u10", "u15", "sectores"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 0, 1, 2, 3])
    ap.add_argument("--cost-bps", type=float, default=0.0)
    ap.add_argument("--n-configs", type=int, default=None,
                    help="configuraciones evaluadas en todo el proyecto; "
                         "por defecto se lee de results/configuration_ledger.json")
    args = ap.parse_args()

    ledger_path = Path("results/configuration_ledger.json")
    if args.n_configs is not None:
        n_configs = args.n_configs
    elif ledger_path.exists():
        n_configs = int(json.loads(ledger_path.read_text())["total"])
    else:
        n_configs = None

    all_z, all_series = {}, {}
    rows = []

    for universe in args.universes:
        prices = load(universe)
        years = list(range(first_complete_year(prices), 2025))
        series = collect(prices, years, args.seeds, args.cost_bps)
        reference = series["equal_weight"]

        print("=" * 78)
        print(f"UNIVERSO {universe}: {prices.shape[1]} activos, "
              f"anos {years[0]}-{years[-1]}, {len(reference)} meses, "
              f"costes {args.cost_bps:.0f} pb")
        print()
        print(f"{'estrategia':16s} {'dif %/mes':>10s} {'IC95 bloques':>22s} "
              f"{'Sharpe':>8s} {'p LW':>7s}")

        for name, dated_values in series.items():
            if name == "equal_weight":
                continue
            values = dated_values.to_numpy()
            diff = values - reference.to_numpy()
            lo, hi = stationary_bootstrap_ci(diff, n_boot=3000, block=6.0)
            lw = sharpe_difference_test(values, reference.to_numpy(), n_boot=1500, block=6)
            t = paired_test(values, reference.to_numpy())

            key = f"{universe}:{name}"
            all_series[key] = pd.Series(diff, index=dated_values.index)
            all_z[key] = lw["estadistico"]
            rows.append({
                "universo": universe, "estrategia": name,
                "dif_media_mensual": t["diferencia_media"],
                "ic95_lo": lo, "ic95_hi": hi,
                "ic_incluye_cero": bool(lo <= 0 <= hi),
                "sharpe": lw["sharpe_a"], "sharpe_1n": lw["sharpe_b"],
                "dif_sharpe": lw["diferencia"], "z_sharpe": lw["estadistico"],
                "p_ledoit_wolf": lw["p_bootstrap"],
            })
            print(f"{name:16s} {t['diferencia_media']*100:+10.4f} "
                  f"[{lo*100:+8.4f},{hi*100:+8.4f}] {lw['diferencia']:+8.4f} "
                  f"{lw['p_bootstrap']:7.4f}")
        print()

    df = pd.DataFrame(rows)
    df["generado"] = pd.Timestamp.now().strftime("%Y-%m-%d %H:%M")

    # Se FUNDE con lo que ya hubiera, en lugar de sobrescribirlo. La version
    # anterior escribia el fichero entero, de modo que correr un solo universo
    # borraba los demas sin avisar: `run_all_3.sh` lo invoco con `--universes
    # amplio` y dejo la tabla de 0 pb con amplio y nada mas, ya commiteada. Solo
    # se reemplazan las filas de los universos recalculados aqui; la columna
    # `generado` deja ver cuando se produjo cada fila, porque una tabla que
    # acumula entre ejecuciones puede mezclar versiones del codigo.
    path = Path(f"results/final_analysis_{int(args.cost_bps)}bps.csv")
    if path.exists():
        previous = pd.read_csv(path)
        kept = previous[~previous["universo"].isin(args.universes)]
        if len(kept):
            print(f"se conservan {len(kept)} filas de "
                  f"{sorted(kept['universo'].unique())}")
        replaced = len(previous) - len(kept)
        if replaced:
            print(f"se reemplazan {replaced} filas de {sorted(args.universes)}")
        df = pd.concat([kept, df], ignore_index=True)
    # ------------------------------------------------------------- Holm
    # El plan declara Holm-Bonferroni por familia = universo sobre la METRICA
    # PRIMARIA, que es el Sharpe agregado. Se aplica sobre la tabla ya fundida,
    # no solo sobre los universos recalculados aqui, porque la familia es el
    # universo completo y correr un subconjunto no debe cambiar la correccion de
    # los demas.
    df = add_holm(df, level=args.level)
    df.to_csv(path, index=False)
    print(f"escrito {path} con {len(df)} filas, "
          f"universos {sorted(df['universo'].unique())}")

    print()
    print("HOLM-BONFERRONI SOBRE LA METRICA PRIMARIA (Sharpe), familia = universo")
    for universe in sorted(df["universo"].unique()):
        block = df[df["universo"] == universe].sort_values("p_ledoit_wolf")
        survivors = block[block["holm_rechaza"]]
        print(f"  {universe:9s} {len(block)} brazos, "
              f"menor p = {block['p_ledoit_wolf'].iloc[0]:.4f} "
              f"({block['estrategia'].iloc[0]}), "
              f"sobreviven a Holm: {len(survivors)}"
              + (f" -> {sorted(survivors['estrategia'])}" if len(survivors) else ""))

    # ---------------------------------------------------------- deflacion
    print("=" * 78)
    print("CONTABILIDAD DE LA BUSQUEDA")
    corr, names = pairwise_correlation_matrix(all_series)
    rho = average_off_diagonal(corr)
    best_key = max(all_z, key=lambda k: all_z[k])
    best_z = all_z[best_key]

    print(f"  comparaciones en esta tabla        : {len(all_z)}")
    print(f"  correlacion media entre ellas      : {rho:.4f}")
    if n_configs is None:
        n_configs = len(all_z)
        print("  aviso: sin registro de configuraciones; se usa solo esta tabla,")
        print("         lo cual SUBESTIMA la busqueda real del proyecto.")
    print(f"  configuraciones contabilizadas     : {n_configs}")
    print(f"  equivalente independiente          : {effective_trials(n_configs, rho):.1f}")
    print()
    print(f"  mejor estadistico observado        : {best_key} con z = {best_z:.4f}")
    print(f"  umbral deflactado al 5%            : {critical_z(n_configs, rho, 0.05):.4f}")
    print(f"  p deflactado                       : "
          f"{deflated_pvalue(best_z, n_configs, rho):.4f}")
    print(f"  sobrevive a la deflacion           : "
          f"{best_z > critical_z(n_configs, rho, 0.05)}")

    # --------------------------------------- deflacion sin equicorrelacion
    # La version de arriba aplana la matriz a su correlacion media, que supone
    # que todas las configuraciones se parecen entre si por igual. Es falso: las
    # semillas de un metodo son casi la misma serie, y dos universos distintos
    # comparten poco. Aqui se simula el maximo a partir de la matriz observada,
    # conservando esa estructura de bloques.
    print()
    print("  --- sin suponer equicorrelacion ---")
    maxima = empirical_max_distribution(corr, n_configs, n_draws=40_000, seed=0)
    z_emp = empirical_critical_z(maxima, 0.05)
    p_emp = empirical_deflated_pvalue(best_z, maxima)
    print(f"  umbral deflactado empirico al 5%   : {z_emp:.4f}")
    print(f"  p deflactado empirico              : {p_emp:.4f}")
    print(f"  sobrevive                          : {best_z > z_emp}")
    print(f"  diferencia con el analitico        : "
          f"{z_emp - critical_z(n_configs, rho, 0.05):+.4f}")


if __name__ == "__main__":
    main()
