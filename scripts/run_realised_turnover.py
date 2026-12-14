"""Net-of-cost results with realised turnover as the primary measure.

The net-return tables should charge costs on the turnover a manager would
actually pay, and not on the change between consecutive targets,
which is zero for equal weight by construction. `run_block_deflation_and_drift.py`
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

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from run_final_analysis import BASELINES, add_holm, dated  # noqa: E402
from run_noise_sweep import LEVELS, noisy_readout_closed  # noqa: E402

from vqaudit.backtest import run_years, summarise  # noqa: E402
from vqaudit.data import first_complete_year, load  # noqa: E402
from vqaudit.sharpe_test import sharpe_difference_test  # noqa: E402
from vqaudit.stats import (holm_bonferroni, paired_test,  # noqa: E402
                           stationary_bootstrap_ci)
from vqaudit.strategies import baseline_strategy, vqa_strategy  # noqa: E402
from vqaudit.weights import equal_weight_fraction  # noqa: E402
from vqaudit.paths import RESULTS_DIR, quiet_third_party_warnings  # noqa: E402

quiet_third_party_warnings()

UNIVERSES = ["u5", "u10", "u15", "sector", "broad"]
SEEDS = [42, 0, 1, 2, 3]
REALISED = {"cost_bps": 10.0, "track_drift": True, "carry_over": True}
# Samples of the secondary result: universe -> first year. The last is 2024.
SECONDARY = {"broad": 2006, "u15": 2016}


def memoised(fn):
    """Cache the weights per window; the window determines them."""
    cache = {}

    def wrapped(window):
        key = (window.index[0], window.index[-1], len(window))
        if key not in cache:
            cache[key] = fn(window)
        return cache[key]

    return wrapped


def realised_turnover(results) -> float:
    """Mean turnover over every rebalance except the first of the backtest."""
    return float(np.concatenate([r.turnovers for r in results])[1:].mean())


def arms_of_the_analysis():
    arms = {n: memoised(baseline_strategy(n)) for n in BASELINES}
    arms.update({f"vqa_seed{s}": memoised(vqa_strategy(seed=s)) for s in SEEDS})
    return arms


def final_analysis(universes):
    """The 45 series at 10 bp with realised turnover, and the reproduction check."""
    rows, discrepancies = [], []
    previous = pd.read_csv(RESULTS_DIR / "drift_robustness_10bps.csv")
    previous = previous[previous.track_drift.astype(bool)].set_index(["universe", "strategy"])
    arms_per_universe = {}

    for universe in universes:
        t0 = time.time()
        prices = load(universe)
        years = list(range(first_complete_year(prices), 2025))
        arms = arms_of_the_analysis()
        arms_per_universe[universe] = (prices, arms)

        # Reproduction of the stored robustness analysis: drift without carry-over.
        for n, f in arms.items():
            r = run_years(prices, years, f, cost_bps=10.0, track_drift=True)
            discrepancies.append(abs(summarise(r, n)["aggregate_sharpe"]
                                     - previous.loc[(universe, n), "sharpe"]))

        target = {n: run_years(prices, years, f, cost_bps=10.0) for n, f in arms.items()}
        real = {n: run_years(prices, years, f, **REALISED) for n, f in arms.items()}
        ref = dated(real["equal_weight"]).to_numpy()
        for n, r in real.items():
            values = dated(r).to_numpy()
            row = {"universe": universe, "strategy": n, "months": len(values),
                    "sharpe": summarise(r, n)["aggregate_sharpe"],
                    "target_turnover": summarise(target[n], n)["mean_turnover"],
                    "realised_turnover": realised_turnover(r)}
            if n != "equal_weight":
                lo, hi = stationary_bootstrap_ci(values - ref, n_boot=3000, block=6.0)
                lw = sharpe_difference_test(values, ref, n_boot=1500, block=6)
                t = paired_test(values, ref)
                row.update(mean_monthly_diff=t["mean_difference"], ci95_lo=lo, ci95_hi=hi,
                            t_mean=t["t"], p_mean=t["p"],
                            sharpe_1n=lw["sharpe_b"], sharpe_diff=lw["difference"],
                            z_sharpe=lw["statistic"], p_ledoit_wolf=lw["p_bootstrap"])
            rows.append(row)
        print(f"{universe}: {prices.shape[1]} assets, {years[0]}-{years[-1]}, "
              f"{time.time() - t0:.0f} s", flush=True)

    df = pd.DataFrame(rows)
    with_test = add_holm(df[df.strategy != "equal_weight"])
    df = pd.concat([with_test, df[df.strategy == "equal_weight"]], ignore_index=True)
    return df, max(discrepancies), arms_per_universe


def secondary(arms_per_universe):
    """Paired test on the mean monthly return, with Holm, under three cost settings."""
    measurements = {
        "0bp": {"cost_bps": 0.0},
        "10bp_target": {"cost_bps": 10.0},
        "10bp_realised": REALISED,
    }
    rows = []
    for universe, first in SECONDARY.items():
        if universe not in arms_per_universe:
            continue
        prices, arms = arms_per_universe[universe]
        years = list(range(first, 2025))
        for measured, kw in measurements.items():
            series = {n: np.concatenate([r.monthly_returns for r in run_years(prices, years, f, **kw)])
                      for n, f in arms.items()}
            ref = series["equal_weight"]
            detail = {n: paired_test(s, ref) for n, s in series.items() if n != "equal_weight"}
            holm = holm_bonferroni({n: t["p"] for n, t in detail.items()})
            for n, t in detail.items():
                rows.append({"universe": universe, "years": f"{years[0]}-{years[-1]}",
                              "months": t["n"], "measured": measured, "strategy": n,
                              "mean_monthly_diff": t["mean_difference"], "t": t["t"],
                              "p": t["p"], "holm_threshold": holm[n]["threshold"],
                              "holm_rejects": holm[n]["rejects"]})
    return pd.DataFrame(rows)


def noise(universe):
    """The noise sweep with turnover under both measures; no cost is charged."""
    previous = pd.read_csv(RESULTS_DIR / f"noise_sweep_{universe}.csv")
    prices = load(universe)
    years = list(range(2025 - int(previous["years"].iloc[0]), 2025))
    rows = []
    for p in LEVELS:
        f = memoised(vqa_strategy(readout=noisy_readout_closed(p)))
        res = run_years(prices, years, f)
        real = run_years(prices, years, f, track_drift=True, carry_over=True)
        rows.append({
            "strategy": f"vqa_p{p:g}", "p": p,
            "aggregate_sharpe": summarise(res, "")["aggregate_sharpe"],
            "equal_weight_share": float(np.mean(
                [equal_weight_fraction(w) for r in res for w in r.weights.values()])),
            "target_turnover": summarise(res, "")["mean_turnover"],
            "realised_turnover": realised_turnover(real),
        })
    f = baseline_strategy("equal_weight")
    res = run_years(prices, years, f)
    real = run_years(prices, years, f, track_drift=True, carry_over=True)
    rows.append({"strategy": "equal_weight", "p": np.nan,
                  "aggregate_sharpe": summarise(res, "")["aggregate_sharpe"],
                  "equal_weight_share": 1.0,
                  "target_turnover": summarise(res, "")["mean_turnover"],
                  "realised_turnover": realised_turnover(real)})
    df = pd.DataFrame(rows)
    df.insert(1, "years", f"{years[0]}-{years[-1]}")
    discrepancy = max(
        np.abs(df["aggregate_sharpe"].to_numpy() - previous["aggregate_sharpe"].to_numpy()).max(),
        np.abs(df["equal_weight_share"].to_numpy()
               - previous["equal_weight_share"].to_numpy()).max(),
        np.abs(df["target_turnover"].to_numpy() - previous["mean_turnover"].to_numpy()).max())
    return df, discrepancy


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true",
                    help="reduced run that writes nothing")
    args = ap.parse_args()
    quick = args.quick
    universes = ["u5"] if quick else UNIVERSES

    df, discrepancy, arms_per_universe = final_analysis(universes)
    print()
    print("REPRODUCTION of drift_robustness_10bps.csv (drift, no carry-over)")
    print(f"  max |Sharpe - stored|: {discrepancy:.2e}")

    print()
    print("FINAL ANALYSIS AT 10 bp, REALISED TURNOVER")
    with_test = df[df.strategy != "equal_weight"]
    for universe in universes:
        block = with_test[with_test.universe == universe].sort_values("p_ledoit_wolf")
        quantum = block[block.strategy.str.startswith("vqa")]
        classical = block[~block.strategy.str.startswith("vqa")]
        ew = df[(df.universe == universe) & (df.strategy == "equal_weight")].iloc[0]
        print(f"  {universe:9s} rejections {int(block.holm_rejects.sum())} "
              f"{sorted(block[block.holm_rejects].strategy)} | "
              f"smallest quantum p {quantum.p_ledoit_wolf.min():.4f} | "
              f"smallest classical p {classical.p_ledoit_wolf.iloc[0]:.4f} "
              f"({classical.strategy.iloc[0]}) | "
              f"1/N turnover {ew.realised_turnover:.4f}")

    sec = secondary(arms_per_universe)
    if len(sec):
        print()
        print("SECONDARY: paired test on the mean monthly return, arms that reject under Holm")
        print(sec[sec.holm_rejects].to_string(index=False, float_format=lambda v: f"{v:.4f}"))
        print("  seed 42 of each sample:")
        print(sec[sec.strategy == "vqa_seed42"].to_string(
            index=False, float_format=lambda v: f"{v:.4f}"))

    noise_levels = {}
    for universe in ([] if quick else ["sector", "broad"]):
        noise_levels[universe], d = noise(universe)
        print()
        print(f"NOISE SWEEP, {universe}: max discrepancy with the stored file {d:.2e}")
        print(noise_levels[universe].to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    if quick:
        print()
        print("(--quick: nothing written)")
        return

    df.to_csv(RESULTS_DIR / "final_analysis_10bps_realised.csv", index=False)
    sec.to_csv(RESULTS_DIR / "secondary_mean_return_realised.csv", index=False)
    for universe, table in noise_levels.items():
        table.to_csv(RESULTS_DIR / f"noise_sweep_{universe}_realised.csv", index=False)
    print()
    print("written results/final_analysis_10bps_realised.csv, "
          "results/secondary_mean_return_realised.csv and "
          "results/noise_sweep_<universe>_realised.csv")


if __name__ == "__main__":
    main()
