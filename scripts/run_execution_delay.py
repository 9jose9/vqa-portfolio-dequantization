"""Does buying the portfolio one trading day later change the final analysis?

The engine credits the new portfolio with the return of the first trading day of
the month, measured from the previous close, so the portfolio is bought in
effect at the same close that ends the estimation window. This script recomputes
the 45 series of the final analysis with `execution_lag=1`: same weights, bought
at the close of the first trading day and held until that of the next month.

The design, the predictions and what would change the article are fixed in
`PRESPECIFICATION_EXECUTION_DELAY.md`. Whatever comes out is reported.

Before writing, the script checks that without the delay it reproduces
`results/final_analysis_0bps.csv` and `results/final_analysis_10bps_realised.csv`.

Output: `results/execution_delay.csv`, one row per universe, arm, cost level and
execution.

Usage:
    python scripts/run_execution_delay.py
    python scripts/run_execution_delay.py --quick   # u5 only, writes nothing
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
from run_realised_turnover import (REALISED, UNIVERSES,  # noqa: E402
                                   arms_of_the_analysis, realised_turnover)

from vqaudit.backtest import run_years, summarise  # noqa: E402
from vqaudit.data import first_complete_year, load  # noqa: E402
from vqaudit.paths import RESULTS_DIR, quiet_third_party_warnings  # noqa: E402
from vqaudit.sharpe_test import sharpe_difference_test  # noqa: E402

quiet_third_party_warnings()

COSTS = {0: {"cost_bps": 0.0}, 10: REALISED}
STORED = {0: "final_analysis_0bps.csv", 10: "final_analysis_10bps_realised.csv"}
KEY = ["universe", "strategy", "cost_bps"]


def series(universe) -> list[dict]:
    prices = load(universe)
    years = list(range(first_complete_year(prices), 2025))
    arms = arms_of_the_analysis()
    rows = []
    for cost, options in COSTS.items():
        for lag in (0, 1):
            results = {n: run_years(prices, years, f, execution_lag=lag, **options)
                       for n, f in arms.items()}
            reference = dated(results["equal_weight"]).to_numpy()
            for n, r in results.items():
                row = {"universe": universe, "strategy": n, "cost_bps": cost,
                       "execution_lag": lag, "months": len(reference),
                       "sharpe": summarise(r, n)["aggregate_sharpe"]}
                if cost:
                    row["realised_turnover"] = realised_turnover(r)
                if n != "equal_weight":
                    lw = sharpe_difference_test(dated(r).to_numpy(), reference,
                                                n_boot=1500, block=6)
                    row.update(sharpe_diff=lw["difference"], z_sharpe=lw["statistic"],
                               p_ledoit_wolf=lw["p_bootstrap"])
                rows.append(row)
    return rows


def with_holm(df) -> pd.DataFrame:
    parts = []
    for _, block in df.groupby(["cost_bps", "execution_lag"]):
        parts.append(add_holm(block[block["strategy"] != "equal_weight"]))
        parts.append(block[block["strategy"] == "equal_weight"])
    return pd.concat(parts, ignore_index=True)


def check_reproduction(df) -> None:
    """Without the delay the statistics must be those already stored."""
    for cost, name in STORED.items():
        stored = pd.read_csv(RESULTS_DIR / name)
        stored = stored[stored["strategy"] != "equal_weight"]
        new = df[(df["cost_bps"] == cost) & (df["execution_lag"] == 0)]
        merged = stored.merge(new, on=["universe", "strategy"], suffixes=("_stored", ""))
        assert len(merged) == 9 * df["universe"].nunique()
        worst = max((merged[c] - merged[f"{c}_stored"]).abs().max()
                    for c in ("z_sharpe", "p_ledoit_wolf"))
        print(f"reproduction of {name}: {len(merged)} rows, max discrepancy {worst:.2e}")
        assert worst < 1e-8, f"{name} is not reproduced"


def report(df) -> None:
    tested = df[df["strategy"] != "equal_weight"].set_index(KEY)
    quantum = tested.index.get_level_values("strategy").str.startswith("vqa")
    for cost in COSTS:
        at_cost = tested.index.get_level_values("cost_bps") == cost
        print(f"\n{cost} bp, without and with the delay")
        for lag in (0, 1):
            d = tested[at_cost & (tested["execution_lag"] == lag)]
            q = tested[at_cost & quantum & (tested["execution_lag"] == lag)]
            print(f"  lag {lag}: Holm rejections {sorted(i[:2] for i in d.index[d['holm_rejects']])}")
            print(f"         largest statistic {d['z_sharpe'].max():.4f} {d['z_sharpe'].idxmax()[:2]}")
            print(f"         smallest quantum p {q['p_ledoit_wolf'].min():.4f} "
                  f"{q['p_ledoit_wolf'].idxmin()[:2]}, Holm threshold "
                  f"{q.loc[q['p_ledoit_wolf'].idxmin(), 'holm_threshold']:.5f}")
        d0, d1 = (tested[at_cost & (tested["execution_lag"] == lag)]["sharpe_diff"] for lag in (0, 1))
        change = 12 ** 0.5 * (d1 - d0)
        print(f"  max |change| in annualised Sharpe difference {change.abs().max():.4f} "
              f"{change.abs().idxmax()[:2]}; quantum arms "
              f"{change[change.index.get_level_values('strategy').str.startswith('vqa')].abs().max():.4f}")
    print("\n1/N, annualised Sharpe")
    print(df[df["strategy"] == "equal_weight"].pivot(
        index="universe", columns=["cost_bps", "execution_lag"], values="sharpe").round(4).to_string())


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true", help="reduced run that writes nothing")
    quick = ap.parse_args().quick

    rows = []
    for universe in (["u5"] if quick else UNIVERSES):
        t0 = time.time()
        rows += series(universe)
        print(f"{universe}: {time.time() - t0:.0f} s", flush=True)
    df = with_holm(pd.DataFrame(rows))
    check_reproduction(df)
    report(df)
    if quick:
        print("\n(--quick: nothing written)")
        return
    df.to_csv(RESULTS_DIR / "execution_delay.csv", index=False)
    print("\nwritten results/execution_delay.csv")


if __name__ == "__main__":
    main()
