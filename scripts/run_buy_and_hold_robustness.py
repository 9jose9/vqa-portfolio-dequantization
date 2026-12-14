"""Does the way the return within a month is computed change any comparison?

The engine inherited from the audited study computes the daily portfolio return
with the target weights and compounds it over the month. That amounts to
rebalancing to the target every day at no cost. A portfolio that is rebalanced
once a month is bought at the target weights and left alone, so its return is
the growth of each asset over the month weighted by the target. The difference
is small per month but systematic: for the equal-weight portfolio it is of the
order of one basis point per month in favour of the inherited computation.

Every figure of the article uses the inherited computation, on both sides of
each comparison. This script measures what the alternative does to the primary
analysis. The 45 series of the final analysis are recomputed with
`buy_and_hold=True`, at 0 bp and at 10 bp charged on realised turnover, with the
same tests, seeds and bootstrap settings as `run_final_analysis.py`.

Whatever comes out is reported. If the set of arms surviving Holm or the largest
statistic changes, that goes into the article as it is.

Before writing, the script checks that with `buy_and_hold=False` it reproduces
the Sharpe ratios of `results/final_analysis_10bps_realised.csv`.

Output: `results/buy_and_hold_robustness.csv`, one row per universe, arm and
cost level, with the figure under each computation side by side.

Usage:
    python scripts/run_buy_and_hold_robustness.py
    python scripts/run_buy_and_hold_robustness.py --quick   # u5 only, writes nothing
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from run_final_analysis import add_holm, dated  # noqa: E402
from run_realised_turnover import UNIVERSES, arms_of_the_analysis  # noqa: E402

from vqaudit.backtest import run_years, summarise  # noqa: E402
from vqaudit.data import first_complete_year, load  # noqa: E402
from vqaudit.sharpe_test import sharpe_difference_test  # noqa: E402
from vqaudit.paths import RESULTS_DIR, quiet_third_party_warnings  # noqa: E402

quiet_third_party_warnings()

COSTS = {
    0: {"cost_bps": 0.0},
    10: {"cost_bps": 10.0, "track_drift": True, "carry_over": True},
}


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true",
                    help="reduced run that writes nothing")
    args = ap.parse_args()
    quick = args.quick
    universes = ["u5"] if quick else UNIVERSES
    saved = pd.read_csv(RESULTS_DIR / "final_analysis_10bps_realised.csv")
    saved = saved.set_index(["universe", "strategy"])["sharpe"]

    rows, discrepancies = [], []
    for universe in universes:
        t0 = time.time()
        prices = load(universe)
        years = list(range(first_complete_year(prices), 2025))
        arms = arms_of_the_analysis()
        for cost, kw in COSTS.items():
            for keep in (False, True):
                res = {n: run_years(prices, years, f, buy_and_hold=keep, **kw)
                       for n, f in arms.items()}
                ref = dated(res["equal_weight"]).to_numpy()
                for n, r in res.items():
                    sharpe = summarise(r, n)["aggregate_sharpe"]
                    if cost == 10 and not keep:
                        discrepancies.append(abs(sharpe - saved[(universe, n)]))
                    row = {"universe": universe, "strategy": n, "cost_bps": cost,
                            "buy_and_hold": keep, "sharpe": sharpe}
                    if n != "equal_weight":
                        lw = sharpe_difference_test(dated(r).to_numpy(), ref,
                                                    n_boot=1500, block=6)
                        row.update(sharpe_diff=lw["difference"], z_sharpe=lw["statistic"],
                                    p_ledoit_wolf=lw["p_bootstrap"])
                    rows.append(row)
        print(f"{universe}: {prices.shape[1]} assets, {years[0]}-{years[-1]}, "
              f"{time.time() - t0:.0f} s", flush=True)

    df = pd.DataFrame(rows)
    parts = []
    for (_, _), block in df.groupby(["cost_bps", "buy_and_hold"]):
        parts.append(add_holm(block[block.strategy != "equal_weight"]))
        parts.append(block[block.strategy == "equal_weight"])
    df = pd.concat(parts, ignore_index=True)

    print()
    print("REPRODUCTION of final_analysis_10bps_realised.csv (inherited return, 10 bp)")
    print(f"  max |Sharpe - stored|: {max(discrepancies):.2e}")

    key = ["universe", "strategy", "cost_bps"]
    a = df[~df.buy_and_hold.astype(bool)].set_index(key)
    b = df[df.buy_and_hold.astype(bool)].set_index(key)
    print()
    print("EQUAL WEIGHT: annualised Sharpe, inherited against buy and hold")
    ew = pd.DataFrame({"inherited": a.sharpe, "buy_and_hold": b.sharpe}).xs(
        "equal_weight", level="strategy")
    print(ew.to_string(float_format=lambda v: f"{v:.4f}"))

    tested = a.index[a.p_ledoit_wolf.notna()]
    print()
    for cost in COSTS:
        idx = [i for i in tested if i[2] == cost]
        dz = (b.z_sharpe[idx] - a.z_sharpe[idx])
        dp = (b.p_ledoit_wolf[idx] - a.p_ledoit_wolf[idx])
        dd = (b.sharpe_diff[idx] - a.sharpe_diff[idx]) * 12 ** 0.5
        ra = sorted((i[0], i[1]) for i in idx if a.holm_rejects[i])
        rb = sorted((i[0], i[1]) for i in idx if b.holm_rejects[i])
        quant = [i for i in idx if i[1].startswith("vqa")]
        print(f"{cost} bp")
        print(f"  Holm rejections, inherited   : {ra}")
        print(f"  Holm rejections, buy and hold: {rb}")
        print(f"  largest statistic            : {a.z_sharpe[idx].max():.4f} -> "
              f"{b.z_sharpe[idx].max():.4f} ({b.z_sharpe[idx].idxmax()[:2]})")
        print(f"  smallest quantum p           : {a.p_ledoit_wolf[quant].min():.4f} -> "
              f"{b.p_ledoit_wolf[quant].min():.4f}")
        print(f"  max |change| in annualised Sharpe difference: {dd.abs().max():.4f} "
              f"{dd.abs().idxmax()[:2]}")
        print(f"  max |change| in z: {dz.abs().max():.4f}; in p: {dp.abs().max():.4f} "
              f"{dp.abs().idxmax()[:2]} ({a.p_ledoit_wolf[dp.abs().idxmax()]:.4f} -> "
              f"{b.p_ledoit_wolf[dp.abs().idxmax()]:.4f})")

    if quick:
        print()
        print("(--quick: nothing written)")
        return
    df.to_csv(RESULTS_DIR / "buy_and_hold_robustness.csv", index=False)
    print()
    print("written results/buy_and_hold_robustness.csv")


if __name__ == "__main__":
    main()
