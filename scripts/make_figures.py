"""Generate the figures from the results already computed.

The figures were originally fixed to `u15`, the universe with survivorship bias
and the only one where the method appears to work. The conclusions of the work
now rest on sectores and amplio, so illustrating them with u15 figures would
show the favourable case. The script is parametrised by universe and the three
versions are generated, with the universe name in the file name so that none
overwrites another.
"""
from __future__ import annotations

import argparse
import warnings

from pathlib import Path

import numpy as np
import pandas as pd

from vqaudit.backtest import run_years
from vqaudit.data import first_complete_year, load
from vqaudit.figures import (figure_budget, figure_effort_robustness,
                             figure_noise_collapse, figure_noise_control,
                             figure_permutation, figure_size_scaling,
                             figure_weight_blocks)
from vqaudit.strategies import vqa_strategy

warnings.filterwarnings("ignore")

RESULTS = Path("results")

# `first_complete_year` returns 2005 for amplio, but the whole battery of the
# broad universe was run with 2006 (that is what `run_all_3.sh` sets, and the
# comment in `data.py` says 2006). The blocks figure recomputes the backtest
# instead of reading it from a CSV, so without this it would draw a year that no
# table contains.
FIRST_YEAR = {"amplio": 2006}


def _first_existing(*candidates: str) -> Path:
    """The files of a single experiment do not follow a single convention.

    `permutation_u15.csv` versus `permtest_sectores.csv`, and the backtests of
    the clean universes carry the year range in the name. Rather than renaming
    results already published (which would break the references in
    the article), it is resolved here.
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
    return figure_weight_blocks(weights, list(prices.columns),
                                name=f"weight_blocks_{universe}")


def permutation(universe: str, years: list[int]):
    # `permtest_*` (200 permutations) is preferred, since it is the one used by
    # the table of sources of variation. `permutation_*` would give a u15 figure
    # based on 29 permutations over 2016-2024 while the table cites 200 over
    # 2018-2024.
    df = pd.read_csv(_first_existing(f"permtest_{universe}.csv",
                                     f"permutation_{universe}.csv"))
    original = float(df.iloc[0]["retorno_medio_anual"])
    rest = df.iloc[1:]["retorno_medio_anual"].to_numpy()
    n_years = int(df.iloc[0]["anos"])

    # The band between methods is taken from the backtest that covers the SAME
    # years as the permutations. For u15 there are two, of seven and of nine
    # years, and mixing them would draw a band for one period over a
    # distribution from another.
    back = None
    for path in sorted(RESULTS.glob(f"backtest_{universe}_0bps*.csv")):
        candidate = pd.read_csv(path).set_index("estrategia")
        if int(candidate["anos"].iloc[0]) == n_years:
            back = candidate
    if back is None:
        raise FileNotFoundError(f"backtest of {universe} with {n_years} years")
    spread = abs(float(back.loc["equal_weight", "retorno_medio_anual"])
                 - float(back.loc["max_sharpe", "retorno_medio_anual"]))
    return figure_permutation(rest, original, spread,
                              name=f"permutation_{universe}",
                              period=f"{2025 - n_years}-2024")


def budget(universe: str, years: list[int]):
    df = pd.read_csv(RESULTS / f"budget_sweep_{universe}.csv")
    sweep = df[df["presupuesto"].notna()].sort_values("presupuesto")
    reference = float(df.loc[df["estrategia"] == "equal_weight",
                             "sharpe_agregado"].iloc[0])
    return figure_budget(
        [int(b) for b in sweep["presupuesto"]],
        sweep["sharpe_agregado"].to_numpy(),
        sweep["fraccion_equiponderada"].to_numpy(),
        reference,
        name=f"budget_{universe}",
    )


def noise(universe: str, years: list[int]):
    df = pd.read_csv(RESULTS / f"random_tilt_{universe}.csv").set_index("estrategia")
    noise_rows = df[df.index.str.startswith("ruido")]
    return figure_noise_control(
        float(df.loc["vqa_seed42", "sharpe_agregado"]),
        noise_rows["sharpe_agregado"].to_numpy(),
        float(df.loc["equal_weight", "sharpe_agregado"]),
        name=f"noise_control_{universe}",
    )


# --------------------------------------------------------------------------
# Figures that do not depend on the universe or that combine them. All visible
# text is in ENGLISH, because it is printed in the article.
# --------------------------------------------------------------------------

NOISE_NOTE = {
    "sectores": "no longer selecting,\nyet still ABOVE\nthe benchmark",
    "amplio": "no longer selecting,\nand INDISTINGUISHABLE\nfrom the benchmark",
}
NOISE_TITLE = {
    "sectores": "sector universe, 9 assets, 2004-2024",
    "amplio": "broad universe, 32 assets, 2006-2024",
}


def noise_collapse(universe: str):
    """The collapse towards 1/N as the noise increases. The central figure of the article."""
    df = pd.read_csv(RESULTS / f"noise_sweep_{universe}.csv")
    sweep = df[df["p"].notna()].sort_values("p")
    reference = float(df.loc[df["estrategia"] == "equal_weight",
                             "sharpe_agregado"].iloc[0])
    return figure_noise_collapse(
        list(sweep["p"]),
        sweep["fraccion_equiponderada"].to_numpy(),
        sweep["sharpe_agregado"].to_numpy(),
        reference,
        universe_label=NOISE_TITLE.get(universe, universe),
        note=NOISE_NOTE.get(universe),
        name=f"noise_collapse_{universe}",
    )


def size_scaling(universe: str = "amplio"):
    """The circuit lies between 1/N and minimum variance at all sizes."""
    df = pd.read_csv(RESULTS / f"size_sweep_{universe}.csv")
    classical = df[~df["brazo"].isin(["vqa", "equal_weight"])]
    sizes = [int(n) for n in sorted(df["n"].unique())]
    media, sd = {}, {}
    for brazo in ("vqa", "equal_weight", "min_variance"):
        por_n = df[df["brazo"] == brazo].groupby("n")["sharpe_agregado"]
        media[brazo] = por_n.mean().to_numpy()
        sd[brazo] = por_n.std(ddof=1).to_numpy()
    # The best classical arm is chosen WITHIN each draw and then averaged;
    # choosing it on the mean would favour the circuit.
    best = (classical.groupby(["n", "extraccion"])["sharpe_agregado"].max()
            .groupby("n").mean().to_numpy())
    return figure_size_scaling(sizes, media["vqa"], best, media["equal_weight"],
                               min_variance=media["min_variance"], sd=sd,
                               n_draws=int(df["extraccion"].nunique()))


def effort_robustness(universe: str = "sectores"):
    """The classical control reaches the same optimum from anywhere."""
    df = pd.read_csv(RESULTS / f"effort_sweep_{universe}.csv")
    arms = {k: df[df["brazo"] == k]["coste_medio"].to_numpy()
            for k in ("control_coseno", "control_tanh", "vqc_L1_chain")}
    return figure_effort_robustness(
        arms, ["cosine control", "tanh control", "circuit L1 chain"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--universes", nargs="+",
                    default=["sectores", "amplio", "u15"])

    ap.add_argument("--from-results", "--solo-desde-resultados",
                    dest="solo_desde_resultados", action="store_true",
                    help="regenerate only the figures read from results/, "
                         "without recomputing any backtest")
    args = ap.parse_args()

    if args.solo_desde_resultados:
        print(permutation("u15", []))
        print(budget("sectores", []))
        for u in ("sectores", "amplio"):
            print(noise_collapse(u))
        print(size_scaling("amplio"))
        return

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
            except KeyError as exc:
                print(f"  {name:14s} pending: missing column or row {exc}")

    print("=== global figures ===")
    for name, fn, arg in [("noise sectores", noise_collapse, "sectores"),
                          ("noise amplio", noise_collapse, "amplio"),
                          ("size", size_scaling, "amplio"),
                          ("effort", effort_robustness, "sectores")]:
        try:
            print(f"  {name:14s} -> {fn(arg)}")
        except FileNotFoundError as exc:
            print(f"  {name:14s} pending: missing {exc}")


if __name__ == "__main__":
    main()
