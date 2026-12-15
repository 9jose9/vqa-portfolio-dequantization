"""The tables of the article, rebuilt from `results/`.

One function per table. Each returns a data frame with the rows and columns the
article prints, unrounded. Nothing is recomputed from the prices: the functions
only read stored files. `scripts/report_tables.py` prints them and
`tests/test_article_tables.py` compares every cell with the printed article.

Table numbers are those of the journal version. Of Table 1 only the two backtest
rows are stored results; its simulator rows and the one on the cosine control are
assertions of the test suite.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from vqaudit.paths import RESULTS_DIR

ARMS = {"Cosine": "control_cosine", "Tanh": "control_tanh", "Circuit": "vqc_L1_chain"}
ZERO_GAP = 1e-6


def _csv(name: str) -> pd.DataFrame:
    return pd.read_csv(RESULTS_DIR / name)


def table_1() -> pd.DataFrame:
    """Verification of the closed form: the two backtest rows."""
    record = json.loads((RESULTS_DIR / "verification_backtest.json").read_text(encoding="utf-8"))
    return pd.DataFrame(
        {"discrepancy": [record["max_abs_diff_weights"], record["max_abs_diff_monthly_return"]]},
        index=["backtest, weights", "backtest, monthly returns"])


def table_2() -> pd.DataFrame:
    """Fraction of the simplex the readout attains."""
    return _csv("reachability_fraction.csv").set_index("n")[["fraction", "ci95_lo", "ci95_hi"]]


def table_3() -> pd.DataFrame:
    """Sources of variation in annual return, in percentage points."""
    backtests = {"u15": "backtest_u15_0bps_2016_2024.csv",
                 "sector": "backtest_sector_0bps_2004_2024.csv",
                 "broad": "backtest_broad_0bps_2006_2024.csv"}
    columns = {}
    for universe, backtest in backtests.items():
        order = _csv(f"permtest_{universe}.csv")
        order = order.loc[order["permutation"].notna(), "mean_annual_return"]
        budget = _csv(f"budget_sweep_{universe}.csv")
        budget = budget.loc[budget["budget"].notna(), "mean_annual_return"]
        columns[universe] = [np.ptp(order), np.ptp(budget), _method_difference(backtest)]
    return 100 * pd.DataFrame(columns, index=["ordering", "budget", "method"])


def _method_difference(backtest: str) -> float:
    annual = _csv(backtest).set_index("strategy")["mean_annual_return"]
    return abs(annual["equal_weight"] - annual["max_sharpe"])


def table_3_caption() -> float:
    """Method difference of the 15-asset universe over 2018-2024."""
    return 100 * _method_difference("backtest_u15_0bps_2018_2024.csv")


def table_4() -> pd.DataFrame:
    """Alphabetical ordering against 200 random relabellings."""
    rows = {}
    for universe in ("sector", "broad", "u15"):
        df = _csv(f"permtest_{universe}.csv")
        df = df[df["permutation"].notna()]
        original = df["permutation"].astype(str) == "original"
        alphabetical = df.loc[original, "aggregate_sharpe"].iloc[0]
        relabelled = df.loc[~original, "aggregate_sharpe"]
        rows[universe] = {"alphabetical": alphabetical, "mean": relabelled.mean(),
                          "sd": relabelled.std(ddof=1),
                          "percentile": (relabelled < alphabetical).mean(),
                          "relabellings": len(relabelled)}
    return pd.DataFrame(rows).T


def _best_cost(by: str) -> pd.DataFrame:
    best = _csv("effort_sweep_sector.csv").pivot_table(
        index=by, columns="arm", values="mean_cost", aggfunc="min")
    return best[list(ARMS.values())].set_axis(list(ARMS), axis=1)


def table_5() -> pd.DataFrame:
    """Best training cost by budget."""
    return _best_cost("budget")


def table_6() -> pd.DataFrame:
    """Best training cost by optimiser and by initialisation."""
    return pd.concat([_best_cost("optimiser"), _best_cost("initialisation")])


def table_7() -> pd.DataFrame:
    """Training cost over the 126 configurations of each arm."""
    sweep = _csv("effort_sweep_sector.csv")
    best_control = sweep.loc[sweep["arm"] != ARMS["Circuit"], "mean_cost"].min()
    rows = {}
    for label, arm in ARMS.items():
        cost = sweep.loc[sweep["arm"] == arm, "mean_cost"]
        rows[label] = {"best": cost.min(), "median": cost.median(),
                       **{f"within_{tol}": (cost <= best_control + tol).sum()
                          for tol in (0.001, 0.01, 0.05)}}
    return pd.DataFrame(rows).T


def table_8() -> pd.DataFrame:
    """Depolarising noise in the sector universe."""
    df = _csv("noise_sweep_sector_realised.csv")
    index = df["p"].astype(object).where(df["p"].notna(), "equal weight")
    return df.set_index(index)[["equal_weight_share", "aggregate_sharpe", "realised_turnover"]]


def table_9() -> pd.DataFrame:
    """Finite sampling of the readout at p = 0.40."""
    parts = {}
    for universe in ("sector", "broad"):
        df = _csv(f"finite_shots_{universe}.csv")
        columns = ["equal_weight_share", "realised_turnover"]
        at_p = df[df["p"] == 0.4]
        sampled = at_p[at_p["strategy"] == "sampled"].groupby("shots")[columns].mean()
        sampled.index = sampled.index.astype(int)
        exact = at_p.loc[at_p["strategy"] == "exact", columns].set_axis(["exact"])
        equal = df.loc[df["strategy"] == "equal_weight", columns].set_axis(["equal weight"])
        parts[universe] = pd.concat([sampled, exact, equal])
    return pd.concat(parts, axis=1)


def table_10() -> pd.DataFrame:
    """Universe size sweep, mean over the five draws."""
    df = _csv("size_sweep_broad.csv")
    sharpe = df.pivot_table(index=["draw", "n"], columns="arm", values="aggregate_sharpe")
    classical = sharpe.columns.difference(["vqa", "equal_weight"])
    sharpe["best_classical"] = sharpe[classical].max(axis=1)
    mean = sharpe.groupby("n").mean()
    return pd.DataFrame({
        "fraction": df[df["arm"] == "vqa"].groupby("n")["equal_weight_share"].mean(),
        "circuit": mean["vqa"], "equal_weight": mean["equal_weight"],
        "min_variance": mean["min_variance"], "best_classical": mean["best_classical"],
        "gap": mean["vqa"] - mean["min_variance"]})


def table_11() -> pd.DataFrame:
    """Primary comparisons against 1/N. Sharpe differences are annualised."""
    free, charged = _csv("final_analysis_0bps.csv"), _csv("final_analysis_10bps_realised.csv")
    rows = {}
    for universe in ("u5", "u10", "u15", "sector", "broad"):
        f = free[free["universe"] == universe].set_index("strategy")
        c = charged[charged["universe"] == universe].set_index("strategy")
        quantum = f.index.str.startswith("vqa")
        arm = f.loc[~quantum, "p_ledoit_wolf"].idxmin()
        annual = np.sqrt(12) * f["sharpe_diff"]
        rows[universe] = {
            "months": c["months"].dropna().iloc[0],
            "quantum_lo": annual[quantum].min(), "quantum_hi": annual[quantum].max(),
            "quantum_p_0bp": f.loc[quantum, "p_ledoit_wolf"].min(),
            "quantum_p_10bp": c.loc[c.index.str.startswith("vqa"), "p_ledoit_wolf"].min(),
            "classical_arm": arm, "classical_diff": annual[arm],
            "classical_p_0bp": f.loc[arm, "p_ledoit_wolf"],
            "classical_p_10bp": c.loc[arm, "p_ledoit_wolf"],
            "rejections_0bp": int(f["holm_rejects"].eq(True).sum()),
            "rejections_10bp": int(c["holm_rejects"].eq(True).sum())}
    return pd.DataFrame(rows).T


def table_12() -> pd.DataFrame:
    """Training-cost gap against reachability of the control's optimum."""
    df = _csv("reachability_windows_sector.csv")
    positive = df["gap"] > ZERO_GAP
    return pd.DataFrame(
        {"gap_zero": [(df["reachable"] & ~positive).sum(), (~df["reachable"] & ~positive).sum()],
         "gap_positive": [(df["reachable"] & positive).sum(), (~df["reachable"] & positive).sum()]},
        index=["reachable", "not reachable"])


def table_13() -> pd.DataFrame:
    """Decomposition of the training-cost gap."""
    df = _csv("reachable_optimum_sector.csv")
    rows = {}
    for label, column in {"representation": "representation_gap",
                          "search, 25 restarts": "search_gap_nm",
                          "search, audited": "audited_optimisation_gap"}.items():
        positive = df.loc[df[column] > ZERO_GAP, column]
        rows[label] = {"zero": len(df) - len(positive), "positive": len(positive),
                       "median": positive.median(), "max": positive.max()}
    return pd.DataFrame(rows).T


TABLES = {1: table_1, 2: table_2, 3: table_3, 4: table_4, 5: table_5, 6: table_6, 7: table_7,
          8: table_8, 9: table_9, 10: table_10, 11: table_11, 12: table_12, 13: table_13}
