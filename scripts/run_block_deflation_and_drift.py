"""Two checks that need the monthly series of the final analysis.

`run_final_analysis.py` does not save the series, only their statistics, and
running it again rewrites `results/final_analysis_*.csv`. This script
recomputes the same 45 series with the same code and does NOT touch those
files: it writes two new files and checks that it reproduces what was already
saved.

1. **Block estimator with the full ledger.** The deflated threshold without
   assuming equicorrelation was first computed when the ledger had 1,040
   configurations, and the log of that run gave 4.0981. That log is not part
   of the repository. Here the threshold is recomputed with the current ledger
   total, same seed and same number of draws. First it is checked that the
   mean correlation reproduces the 0.2721 of that log. Both figures are stored
   in the output next to the recomputed ones, as a record of the check; no
   table of the article uses them.
   Output: `results/block_deflation_<count>.json`. The count is in the name so
   that a later ledger does not overwrite the threshold of an earlier one.

2. **Turnover measured against the drifted portfolio.** The net-return
   tables should use realised turnover (`track_drift=True`) and not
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
    python scripts/run_block_deflation_and_drift.py
    python scripts/run_block_deflation_and_drift.py --quick   # u5 only, writes nothing
"""
from __future__ import annotations

import json
import argparse
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from run_final_analysis import BASELINES, add_holm, dated  # noqa: E402

from vqaudit.backtest import run_years, summarise  # noqa: E402
from vqaudit.data import first_complete_year, load  # noqa: E402
from vqaudit.deflation import (average_off_diagonal, critical_z,  # noqa: E402
                               empirical_critical_z, empirical_deflated_pvalue,
                               empirical_max_distribution,
                               pairwise_correlation_matrix)
from vqaudit.sharpe_test import sharpe_difference_test  # noqa: E402
from vqaudit.strategies import baseline_strategy, vqa_strategy  # noqa: E402
from vqaudit.paths import RESULTS_DIR, quiet_third_party_warnings  # noqa: E402

quiet_third_party_warnings()

UNIVERSES = ["u5", "u10", "u15", "sector", "broad"]
SEEDS = [42, 0, 1, 2, 3]
RHO_FROM_LOG = 0.2721


def memoised(fn):
    """Cache the weights per window. The window determines the weights, so
    reusing them across passes with a different cost gives exactly the same."""
    cache = {}

    def wrapped(window):
        key = (window.index[0], window.index[-1], len(window))
        if key not in cache:
            cache[key] = fn(window)
        return cache[key]

    return wrapped


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true",
                    help="reduced run that writes nothing")
    ap.add_argument("--n-configs", type=int, nargs="+", default=None,
                    help="ledger counts to deflate by, one output file each; by "
                         "default the total of results/configuration_ledger.json. "
                         "Earlier counts reproduce the files stored for them")
    args = ap.parse_args()
    quick = args.quick
    universes = ["u5"] if quick else UNIVERSES
    counts = args.n_configs or [int(json.loads(
        (RESULTS_DIR / "configuration_ledger.json").read_text())["total"])]

    diff_0bps, z_0bps, rows = {}, {}, []
    for universe in universes:
        t0 = time.time()
        prices = load(universe)
        years = list(range(first_complete_year(prices), 2025))
        arms = {n: memoised(baseline_strategy(n)) for n in BASELINES}
        arms.update({f"vqa_seed{s}": memoised(vqa_strategy(seed=s)) for s in SEEDS})

        # --- pass at 0 bp: the series that enter the deflation
        series = {n: dated(run_years(prices, years, f, cost_bps=0.0)) for n, f in arms.items()}
        ref = series["equal_weight"].to_numpy()
        for n, s in series.items():
            if n == "equal_weight":
                continue
            lw = sharpe_difference_test(s.to_numpy(), ref, n_boot=1500, block=6)
            diff_0bps[f"{universe}:{n}"] = pd.Series(s.to_numpy() - ref, index=s.index)
            z_0bps[f"{universe}:{n}"] = lw["statistic"]

        # --- two passes at 10 bp: turnover against the target and against the drift
        for drift in (False, True):
            res = {n: run_years(prices, years, f, cost_bps=10.0, track_drift=drift)
                   for n, f in arms.items()}
            ref10 = dated(res["equal_weight"]).to_numpy()
            for n, r in res.items():
                summary = summarise(r, n)
                row = {"universe": universe, "strategy": n, "track_drift": drift,
                        "sharpe": summary["aggregate_sharpe"],
                        "mean_turnover": summary["mean_turnover"]}
                if n != "equal_weight":
                    lw = sharpe_difference_test(dated(r).to_numpy(), ref10, n_boot=1500, block=6)
                    row.update(sharpe_diff=lw["difference"], z_sharpe=lw["statistic"],
                                p_ledoit_wolf=lw["p_bootstrap"])
                rows.append(row)
        print(f"{universe}: {prices.shape[1]} assets, {years[0]}-{years[-1]}, "
              f"{time.time() - t0:.0f} s", flush=True)

    df = pd.DataFrame(rows)
    parts = []
    for drift in (False, True):
        sub = df[(df.track_drift == drift) & (df.strategy != "equal_weight")]
        parts.append(add_holm(sub))
        parts.append(df[(df.track_drift == drift) & (df.strategy == "equal_weight")])
    df = pd.concat(parts, ignore_index=True)

    # ---------------------------------------------- reproduces what was saved
    previous10 = pd.read_csv(RESULTS_DIR / "final_analysis_10bps.csv")
    previous10 = previous10[previous10.universe.isin(universes)]
    undrifted = df[(~df.track_drift.astype(bool)) & (df.strategy != "equal_weight")]
    merged = previous10.merge(undrifted, on=["universe", "strategy"], suffixes=("_prev", ""))
    print()
    print("REPRODUCTION of final_analysis_10bps.csv with track_drift=False")
    print("  matched rows:", len(merged), "of", len(previous10))
    print("  max |z - z_prev|:", float((merged.z_sharpe - merged.z_sharpe_prev).abs().max()))
    print("  max |p - p_prev|:", float((merged.p_ledoit_wolf - merged.p_ledoit_wolf_prev).abs().max()))
    print("  Holm identical:", bool((merged.holm_rejects == merged.holm_rejects_prev).all()))

    previous0 = pd.read_csv(RESULTS_DIR / "final_analysis_0bps.csv")
    previous0 = previous0[previous0.universe.isin(universes)]
    z_prev = {f"{u}:{e}": z for u, e, z in zip(previous0.universe, previous0.strategy, previous0.z_sharpe)}
    print("REPRODUCTION of final_analysis_0bps.csv")
    print("  max |z - z_prev|:", max(abs(z_0bps[k] - z_prev[k]) for k in z_0bps))

    # ------------------------------------------------------------- drift
    print()
    print("TURNOVER AGAINST THE DRIFT, 10 bp")
    for drift in (False, True):
        sub = df[(df.track_drift == drift) & (df.strategy != "equal_weight")]
        alive = sub[sub.holm_rejects.astype(bool)]
        print(f"  track_drift={drift}: surviving Holm "
              f"{[(u, e) for u, e in zip(alive.universe, alive.strategy)]}; "
              f"smallest quantum p "
              f"{float(sub[sub.strategy.str.startswith('vqa')].p_ledoit_wolf.min()):.4f}")
    width = df.pivot_table(index=["universe", "strategy"], columns="track_drift",
                           values=["sharpe", "mean_turnover"])
    print("  max |change in Sharpe|:",
          float((width["sharpe"][True] - width["sharpe"][False]).abs().max()))
    print(width.round(4).to_string())

    if quick:
        print("--quick mode: no file is written and the blocks are not computed")
        return
    df.to_csv(RESULTS_DIR / "drift_robustness_10bps.csv", index=False)

    # ------------------------------------------------------------ blocks
    corr, _ = pairwise_correlation_matrix(diff_0bps)
    rho = average_off_diagonal(corr)
    best = max(z_0bps, key=lambda k: z_0bps[k])
    assert abs(rho - RHO_FROM_LOG) < 5e-4, "the mean correlation does not reproduce that of the log"
    for n_configs in counts:
        block_deflation(n_configs, corr, rho, best, z_0bps[best], len(diff_0bps))


def block_deflation(n_configs, corr, rho, best, best_z, n_series) -> None:
    maxima = empirical_max_distribution(corr, n_configs, n_draws=40_000, seed=0)
    output = {
        "series": n_series,
        "configurations": n_configs,
        "mean_correlation": rho,
        "mean_correlation_from_log": RHO_FROM_LOG,
        "best_statistic": {"key": best, "z": best_z},
        "equicorrelated_threshold_5pct": critical_z(n_configs, rho, 0.05),
        "block_threshold_5pct": empirical_critical_z(maxima, 0.05),
        "block_deflated_p": empirical_deflated_pvalue(best_z, maxima),
        "draws": 40_000,
        "seed": 0,
        "blocks_at_1040_from_log": 4.0981,
    }
    (RESULTS_DIR / f"block_deflation_{n_configs}.json").write_text(
        json.dumps(output, indent=2))
    print()
    print("BLOCK ESTIMATOR")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
