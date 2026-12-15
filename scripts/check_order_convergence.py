"""How much the portfolio moves when the same assets are relisted.

For one training window of the sector universe (2017-2021) the script prints
the order-invariance error: the mean l1 distance between the portfolio obtained
under a random relisting of the assets and the average portfolio over the
relistings. First for the audited circuit, over six relistings, which is the
0.7032 quoted in the article; then for the strengthened arm as the number of
orders it averages grows, over five relistings.

It writes `results/order_invariance_sector.csv` and needs the price data.
"""
from __future__ import annotations

import argparse
import time

import pandas as pd

from vqaudit.data import load
from vqaudit.strategies import vqa_strategy
from vqaudit.strong_vqa import order_invariance_error, strong_vqa_strategy
from vqaudit.paths import RESULTS_DIR, quiet_third_party_warnings

quiet_third_party_warnings()


def main():
    argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    prices = load("sector")
    window = prices.loc["2016-12-31":"2021-12-31"]

    standard = order_invariance_error(vqa_strategy(), window, n_trials=6)
    rows = [{"arm": "audited", "orders": 1, "relistings": 6, "l1_error": standard}]
    print(f"audited circuit, six relistings: error L1 {standard:.4f}")
    print()

    print(f"{'K orders':>10s} {'error L1':>10s} {'s/rebal':>9s}")
    for k in (8, 16, 32, 64, 128):
        t0 = time.time()
        err = order_invariance_error(
            strong_vqa_strategy(n_orders=k, n_restarts=1), window, n_trials=5)
        dt = (time.time() - t0) / 5
        rows.append({"arm": "strengthened", "orders": k, "relistings": 5, "l1_error": err})
        print(f"{k:10d} {err:10.4f} {dt:9.2f}")
    pd.DataFrame(rows).to_csv(RESULTS_DIR / "order_invariance_sector.csv", index=False)


if __name__ == "__main__":
    main()
