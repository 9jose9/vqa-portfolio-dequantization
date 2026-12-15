"""Generate the figures from the results already computed.

The figures were originally fixed to `u15`, the universe with survivorship bias
and the only one where the method appears to work. The conclusions of the work
now rest on sector and broad, so illustrating them with u15 figures would
show the favourable case. The script is parametrised by universe and the three
versions are generated, with the universe name in the file name so that none
overwrites another.
"""
from __future__ import annotations

import argparse

from pathlib import Path

import pandas as pd

from vqaudit.backtest import run_years
from vqaudit.data import first_complete_year, load
from vqaudit.figures import (figure_budget, figure_effort_robustness,
                             figure_noise_collapse, figure_noise_control,
                             figure_permutation, figure_size_scaling,
                             figure_weight_blocks)
from vqaudit.strategies import vqa_strategy
from vqaudit.paths import RESULTS_DIR, quiet_third_party_warnings

quiet_third_party_warnings()

RESULTS = RESULTS_DIR

# `first_complete_year` returns 2005 for broad, but the whole battery of the
# broad universe was run with 2006 (that is what `run_all_3.sh` sets). The
# blocks figure recomputes the backtest
# instead of reading it from a CSV, so without this it would draw a year that no
# table contains.
FIRST_YEAR = {"broad": 2006}


def _first_existing(*candidates: str) -> Path:
    """The first of several result files that exists.

    Some experiments have two result files under different names:
    `permtest_<universe>.csv` holds 200 permutations and
    `permutation_<universe>.csv` the original order and 29. The candidates are
    given in order of preference.
    """
    for candidate in candidates:
        matches = sorted(RESULTS.glob(candidate))
        if matches:
            return matches[0]
    raise FileNotFoundError(f"none of {candidates} in {RESULTS}")


def blocks(universe: str, years: list[int]):
    """Month-by-month weights with the budget that reveals the structure.

    400 is used rather than the article's 100 because with 100 the optimiser
    does not reach the frontier and the blocks are blurred. The figure
    illustrates the mechanism; the results table uses the original budget.
    """
    prices = load(universe)
    res = run_years(prices, years, vqa_strategy(budget=400))
    weights = {d: w for r in res for d, w in r.weights.items()}
    # The weights are stored so that the figure can be redrawn without the
    # price data.
    table = pd.DataFrame.from_dict(weights, orient="index", columns=list(prices.columns))
    table.index.name = "date"
    table.to_csv(RESULTS / f"weights_{universe}_budget400.csv")
    return figure_weight_blocks(weights, list(prices.columns),
                                name=f"weight_blocks_{universe}")


def blocks_from_results(universe: str):
    """The same figure from the stored weights."""
    table = pd.read_csv(RESULTS / f"weights_{universe}_budget400.csv",
                        index_col="date", dtype={"date": str})
    weights = {str(d): row.to_numpy() for d, row in table.iterrows()}
    return figure_weight_blocks(weights, list(table.columns),
                                name=f"weight_blocks_{universe}")


def permutation(universe: str, years: list[int]):
    # `permtest_*` (200 permutations) is preferred, since it is the one used by
    # the table of sources of variation. `permutation_*` would give a u15 figure
    # based on 29 permutations over 2016-2024 while the table cites 200 over
    # 2018-2024.
    df = pd.read_csv(_first_existing(f"permtest_{universe}.csv",
                                     f"permutation_{universe}.csv"))
    original = float(df.iloc[0]["mean_annual_return"])
    rest = df.iloc[1:]["mean_annual_return"].to_numpy()
    n_years = int(df.iloc[0]["years"])

    # The band between methods is taken from the backtest that covers the SAME
    # years as the permutations. For u15 there are two, of seven and of nine
    # years, and mixing them would draw a band for one period over a
    # distribution from another.
    back = None
    for path in sorted(RESULTS.glob(f"backtest_{universe}_0bps*.csv")):
        candidate = pd.read_csv(path).set_index("strategy")
        if int(candidate["years"].iloc[0]) == n_years:
            back = candidate
    if back is None:
        raise FileNotFoundError(f"backtest of {universe} with {n_years} years")
    spread = abs(float(back.loc["equal_weight", "mean_annual_return"])
                 - float(back.loc["max_sharpe", "mean_annual_return"]))
    return figure_permutation(rest, original, spread,
                              name=f"permutation_{universe}",
                              period=f"{2025 - n_years}-2024")


def budget(universe: str, years: list[int]):
    df = pd.read_csv(RESULTS / f"budget_sweep_{universe}.csv")
    sweep = df[df["budget"].notna()].sort_values("budget")
    reference = float(df.loc[df["strategy"] == "equal_weight",
                             "aggregate_sharpe"].iloc[0])
    return figure_budget(
        [int(b) for b in sweep["budget"]],
        sweep["aggregate_sharpe"].to_numpy(),
        sweep["equal_weight_share"].to_numpy(),
        reference,
        name=f"budget_{universe}",
    )


def noise(universe: str, years: list[int]):
    df = pd.read_csv(RESULTS / f"random_tilt_{universe}.csv").set_index("strategy")
    # Both controls: `rotating_noise_s<seed>` and `fixed_noise_s<seed>`.
    noise_rows = df[df.index.str.contains("_noise_s")]
    if noise_rows.empty:
        raise KeyError(f"no noise control rows in random_tilt_{universe}.csv")
    return figure_noise_control(
        float(df.loc["vqa_seed42", "aggregate_sharpe"]),
        noise_rows["aggregate_sharpe"].to_numpy(),
        float(df.loc["equal_weight", "aggregate_sharpe"]),
        name=f"noise_control_{universe}",
    )


# --------------------------------------------------------------------------
# Figures that do not depend on the universe or that combine them. All visible
# text is in ENGLISH, because it is printed in the article.
# --------------------------------------------------------------------------

NOISE_NOTE = {
    "sector": "no longer selecting,\nyet still ABOVE\nthe benchmark",
    "broad": "no longer selecting,\nand INDISTINGUISHABLE\nfrom the benchmark",
}
NOISE_TITLE = {
    "sector": "sector universe, 9 assets, 2004-2024",
    "broad": "broad universe, 32 assets, 2006-2024",
}


def noise_collapse(universe: str):
    """The collapse towards 1/N as the noise increases. The central figure of the article."""
    df = pd.read_csv(RESULTS / f"noise_sweep_{universe}.csv")
    sweep = df[df["p"].notna()].sort_values("p")
    reference = float(df.loc[df["strategy"] == "equal_weight",
                             "aggregate_sharpe"].iloc[0])
    return figure_noise_collapse(
        list(sweep["p"]),
        sweep["equal_weight_share"].to_numpy(),
        sweep["aggregate_sharpe"].to_numpy(),
        reference,
        universe_label=NOISE_TITLE.get(universe, universe),
        note=NOISE_NOTE.get(universe),
        name=f"noise_collapse_{universe}",
    )


def size_scaling(universe: str = "broad"):
    """The circuit lies between 1/N and minimum variance at all sizes."""
    df = pd.read_csv(RESULTS / f"size_sweep_{universe}.csv")
    classical = df[~df["arm"].isin(["vqa", "equal_weight"])]
    sizes = [int(n) for n in sorted(df["n"].unique())]
    mean, sd = {}, {}
    for arm in ("vqa", "equal_weight", "min_variance"):
        by_n = df[df["arm"] == arm].groupby("n")["aggregate_sharpe"]
        mean[arm] = by_n.mean().to_numpy()
        sd[arm] = by_n.std(ddof=1).to_numpy()
    # The best classical arm is chosen WITHIN each draw and then averaged;
    # choosing it on the mean would favour the circuit.
    best = (classical.groupby(["n", "draw"])["aggregate_sharpe"].max()
            .groupby("n").mean().to_numpy())
    return figure_size_scaling(sizes, mean["vqa"], best, mean["equal_weight"],
                               min_variance=mean["min_variance"], sd=sd,
                               n_draws=int(df["draw"].nunique()))


def effort_robustness(universe: str = "sector"):
    """The classical control reaches the same optimum from anywhere."""
    df = pd.read_csv(RESULTS / f"effort_sweep_{universe}.csv")
    arms = {k: df[df["arm"] == k]["mean_cost"].to_numpy()
            for k in ("control_cosine", "control_tanh", "vqc_L1_chain")}
    return figure_effort_robustness(
        arms, ["cosine control", "tanh control", "circuit L1 chain"])


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--universes", nargs="+",
                    default=["sector", "broad", "u15"])

    ap.add_argument("--allow-missing", action="store_true",
                    help="do not fail when a figure cannot be drawn because "
                         "a result file, a row or a column is missing")
    ap.add_argument("--from-results",
                    dest="from_results", action="store_true",
                    help="regenerate only the figures read from results/, "
                         "without recomputing any backtest")
    args = ap.parse_args()

    if args.from_results:
        print(blocks_from_results("sector"))
        print(permutation("u15", []))
        print(budget("sector", []))
        for u in ("sector", "broad"):
            print(noise_collapse(u))
        print(size_scaling("broad"))
        print(effort_robustness("sector"))
        return

    missing = []
    for universe in args.universes:
        prices = load(universe)
        first = FIRST_YEAR.get(universe, first_complete_year(prices))
        years = list(range(first, 2025))
        print(f"=== {universe}: {prices.shape[1]} assets, "
              f"{years[0]}-{years[-1]} ===")
        for name, fn in [("blocks", blocks), ("permutation", permutation),
                         ("budget", budget), ("noise", noise)]:
            try:
                print(f"  {name:14s} -> {fn(universe, years)}")
            except FileNotFoundError as exc:
                print(f"  {name:14s} pending: missing {exc}")
                missing.append(f"{name} {universe}")
            except KeyError as exc:
                print(f"  {name:14s} pending: missing column or row {exc}")
                missing.append(f"{name} {universe}")

    print("=== global figures ===")
    for name, fn, arg in [("noise sector", noise_collapse, "sector"),
                          ("noise broad", noise_collapse, "broad"),
                          ("size", size_scaling, "broad"),
                          ("effort", effort_robustness, "sector")]:
        try:
            print(f"  {name:14s} -> {fn(arg)}")
        except FileNotFoundError as exc:
            print(f"  {name:14s} pending: missing {exc}")
            missing.append(name)

    if missing and not args.allow_missing:
        raise SystemExit("figures not drawn: " + ", ".join(missing))


if __name__ == "__main__":
    main()
