"""Corrected inference, on the declared metric and with the search accounted for.

It brings together the three fixes that were missing from the main analysis:

  2. **Serial dependence.** The series of monthly differences against 1/N has
     autocorrelations of 0.16 to 0.23, so an iid interval is too narrow. A
     stationary block bootstrap is used.

  3. **Declared metric.** The plan fixes the aggregate Sharpe ratio as primary,
     so the Sharpe ratio is tested and not only the mean return, with
     Ledoit-Wolf.

  4. **Accounting for the search.** Holm controls within a declared family; it
     does not control for having evaluated universes, seeds, budgets, ansatzes,
     entanglers, costs and permutations on the same months. The best result is
     deflated by the maximum expected by chance, with the correlation between
     configurations estimated from their own series.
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
    """Monthly series with its date index.

    It is needed to align universes that start in different years. Without
    dates the series can only be stacked if they measure the same thing, which
    is precisely what broke the cross-universe deflation.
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
    """Add the Holm correction by universe over `p_ledoit_wolf`.

    It is recomputed over the whole table each time, so that the file always
    reflects the correct correction for the families it contains.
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
                    help="configurations evaluated in the whole project; "
                         "by default read from results/configuration_ledger.json")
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
        print(f"UNIVERSE {universe}: {prices.shape[1]} assets, "
              f"years {years[0]}-{years[-1]}, {len(reference)} months, "
              f"costs {args.cost_bps:.0f} bp")
        print()
        print(f"{'strategy':16s} {'diff %/month':>10s} {'95% CI blocks':>22s} "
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

    # The result is MERGED with whatever already exists, rather than
    # overwriting it, so that running a single universe does not silently delete
    # the others (`run_all_3.sh` invokes this script with `--universes amplio`).
    # Only the rows of the universes recomputed here are replaced; the
    # `generado` column shows when each row was produced, because a table that
    # accumulates across runs can mix versions of the code.
    path = Path(f"results/final_analysis_{int(args.cost_bps)}bps.csv")
    if path.exists():
        previous = pd.read_csv(path)
        kept = previous[~previous["universo"].isin(args.universes)]
        if len(kept):
            print(f"keeping {len(kept)} rows of "
                  f"{sorted(kept['universo'].unique())}")
        replaced = len(previous) - len(kept)
        if replaced:
            print(f"replacing {replaced} rows of {sorted(args.universes)}")
        df = pd.concat([kept, df], ignore_index=True)
    # ------------------------------------------------------------- Holm
    # The plan declares Holm-Bonferroni per family = universe on the PRIMARY
    # METRIC, which is the aggregate Sharpe ratio. It is applied to the merged
    # table, not only to the universes recomputed here, because the family is
    # the whole universe and running a subset must not change the correction of
    # the others.
    df = add_holm(df, level=args.level)
    df.to_csv(path, index=False)
    print(f"written {path} with {len(df)} rows, "
          f"universes {sorted(df['universo'].unique())}")

    print()
    print("HOLM-BONFERRONI ON THE PRIMARY METRIC (Sharpe), family = universe")
    for universe in sorted(df["universo"].unique()):
        block = df[df["universo"] == universe].sort_values("p_ledoit_wolf")
        survivors = block[block["holm_rechaza"]]
        print(f"  {universe:9s} {len(block)} arms, "
              f"smallest p = {block['p_ledoit_wolf'].iloc[0]:.4f} "
              f"({block['estrategia'].iloc[0]}), "
              f"surviving Holm: {len(survivors)}"
              + (f" -> {sorted(survivors['estrategia'])}" if len(survivors) else ""))

    # ---------------------------------------------------------- deflation
    print("=" * 78)
    print("ACCOUNTING FOR THE SEARCH")
    corr, names = pairwise_correlation_matrix(all_series)
    rho = average_off_diagonal(corr)
    best_key = max(all_z, key=lambda k: all_z[k])
    best_z = all_z[best_key]

    print(f"  comparisons in this table          : {len(all_z)}")
    print(f"  mean correlation among them        : {rho:.4f}")
    if n_configs is None:
        n_configs = len(all_z)
        print("  warning: no configuration ledger; only this table is used,")
        print("           which UNDERSTATES the real search of the project.")
    print(f"  configurations accounted for       : {n_configs}")
    print(f"  independent equivalent             : {effective_trials(n_configs, rho):.1f}")
    print()
    print(f"  best observed statistic            : {best_key} with z = {best_z:.4f}")
    print(f"  deflated threshold at 5%           : {critical_z(n_configs, rho, 0.05):.4f}")
    print(f"  deflated p                         : "
          f"{deflated_pvalue(best_z, n_configs, rho):.4f}")
    print(f"  survives the deflation             : "
          f"{best_z > critical_z(n_configs, rho, 0.05)}")

    # --------------------------------------- deflation without equicorrelation
    # The version above flattens the matrix to its mean correlation, which
    # assumes that all configurations resemble one another equally. That is
    # false: the seeds of a method are almost the same series, and two
    # different universes share little. Here the maximum is simulated from the
    # observed matrix, preserving that block structure.
    print()
    print("  --- without assuming equicorrelation ---")
    maxima = empirical_max_distribution(corr, n_configs, n_draws=40_000, seed=0)
    z_emp = empirical_critical_z(maxima, 0.05)
    p_emp = empirical_deflated_pvalue(best_z, maxima)
    print(f"  empirical deflated threshold at 5% : {z_emp:.4f}")
    print(f"  empirical deflated p               : {p_emp:.4f}")
    print(f"  survives                           : {best_z > z_emp}")
    print(f"  difference from the analytical one : "
          f"{z_emp - critical_z(n_configs, rho, 0.05):+.4f}")


if __name__ == "__main__":
    main()
