"""The stored results give the figures the article quotes.

These tests read only `results/`. They do not re-run any experiment: they check
that the files in the repository are the ones behind the text, at the precision
the article prints, and that the documentation of `results/` covers every file.
A test that fails here means that a result file and the article have drifted
apart.
"""
import json
import re

import pandas as pd
import pytest

from vqaudit.paths import RESULTS_DIR


def _csv(name):
    return pd.read_csv(RESULTS_DIR / name)


def _json(name):
    return json.loads((RESULTS_DIR / name).read_text(encoding="utf-8"))


def test_ledger_counts_2145_configurations():
    ledger = _json("configuration_ledger.json")
    assert ledger["total"] == 2145
    assert sum(entry["n"] for entry in ledger["detail"].values()) == ledger["total"]


def test_deflated_thresholds_at_the_final_count():
    d = _json("block_deflation_2145.json")
    assert d["configurations"] == 2145
    assert round(d["mean_correlation"], 3) == 0.272
    assert round(d["equicorrelated_threshold_5pct"], 2) == 3.94
    assert round(d["block_threshold_5pct"], 2) == 4.33
    assert round(d["block_deflated_p"], 2) == 0.55
    best = d["best_statistic"]["z"]
    assert round(best, 2) == 3.12
    assert best < d["equicorrelated_threshold_5pct"] < d["block_threshold_5pct"]


def test_declared_threshold_of_the_strengthened_contrast():
    declared = _json("threshold_declaration.json")
    assert declared == _json("threshold_sector.json")
    assert declared["configurations"] == 725
    assert round(declared["deflated_threshold_z"], 2) == 3.31


@pytest.mark.parametrize("name", ["final_analysis_0bps.csv",
                                  "final_analysis_10bps_realised.csv"])
def test_no_quantum_arm_survives_holm(name):
    df = _csv(name)
    rejected = df[df["holm_rejects"].eq(True)]
    assert not rejected["strategy"].str.startswith("vqa").any()
    # The only survivor is classical: risk parity on the sector universe.
    assert list(zip(rejected["universe"], rejected["strategy"])) == [("sector", "risk_parity")]


def test_noise_sweep_of_the_sector_universe():
    df = _csv("noise_sweep_sector.csv")
    sweep = df[df["p"].notna()].sort_values("p").set_index("p")
    assert round(sweep.loc[0.0, "aggregate_sharpe"], 4) == 0.8333
    assert round(sweep.loc[0.4, "aggregate_sharpe"], 4) == 0.7688
    assert round(sweep.loc[0.0, "equal_weight_share"], 3) == 0.591
    assert round(sweep.loc[0.4, "equal_weight_share"], 3) == 0.954
    assert sweep["equal_weight_share"].is_monotonic_increasing
    reference = df.loc[df["strategy"] == "equal_weight", "aggregate_sharpe"].iloc[0]
    assert round(reference, 4) == 0.7489


def test_finite_shots_closeness_at_the_highest_noise_level():
    expected = {("sector", 1024): 0.950, ("sector", 4096): 0.952, ("sector", 16384): 0.953,
                ("broad", 1024): 0.979, ("broad", 4096): 0.983}
    for universe in ("sector", "broad"):
        df = _csv(f"finite_shots_{universe}.csv")
        means = (df[(df["strategy"] == "sampled") & (df["p"] == 0.4)]
                 .groupby("shots")["equal_weight_share"].mean())
        for (u, shots), value in expected.items():
            if u == universe:
                assert round(means.loc[shots], 3) == value


def test_sampled_training_without_noise_in_the_sector_universe():
    df = _csv("sampled_training_sector.csv")
    means = df[df["p"] == 0.0].groupby("shots")[["equal_weight_share", "aggregate_sharpe"]].mean()
    assert round(means.loc[1024, "aggregate_sharpe"], 3) == 0.839
    assert round(means.loc[4096, "aggregate_sharpe"], 3) == 0.838
    assert round(means.loc[1024, "equal_weight_share"], 2) == 0.61
    assert round(means.loc[4096, "equal_weight_share"], 2) == 0.60


def test_reachable_optimum_covers_forty_windows():
    df = _csv("reachable_optimum_sector.csv")
    assert len(df) == 40
    assert int(df["excluded_no_positive_return"].sum()) == 0
    assert int((df["representation_gap"] > 1e-6).sum()) == 34


def test_every_result_file_is_documented():
    readme = (RESULTS_DIR / "README.md").read_text(encoding="utf-8")
    patterns = []
    for entry in re.findall(r"`([^`]+\.(?:csv|json|npz))`", readme):
        patterns.append("^" + re.sub(r"<[^>]+>", r"[A-Za-z0-9]+(?:_[0-9]+)?",
                                     re.escape(entry).replace(r"\<", "<").replace(r"\>", ">")) + "$")
    files = [p.name for p in RESULTS_DIR.iterdir() if p.suffix in (".csv", ".json", ".npz")]
    missing = [f for f in files if not any(re.match(p, f) for p in patterns)]
    assert not missing, f"not described in results/README.md: {missing}"


@pytest.mark.parametrize("universe", ["u5", "u10", "u15", "sector", "broad"])
def test_random_tilt_files_hold_both_noise_controls(universe):
    """The control figure selects these rows by name."""
    df = pd.read_csv(RESULTS_DIR / f"random_tilt_{universe}.csv")
    for control in ("rotating_noise_s", "fixed_noise_s"):
        assert df["strategy"].str.startswith(control).sum() > 0, control


def test_execution_delay_against_its_four_predictions():
    """PRESPECIFICATION_EXECUTION_DELAY.md: the first three hold and the fourth fails."""
    df = _csv("execution_delay.csv")
    assert len(df) == 5 * 10 * 2 * 2
    tested = df[df["strategy"] != "equal_weight"]
    delayed = tested[tested["execution_lag"] == 1]
    rejected = delayed[delayed["holm_rejects"].eq(True)]
    assert not rejected["strategy"].str.startswith("vqa").any()
    assert list(zip(rejected["universe"], rejected["strategy"], rejected["cost_bps"])) == [
        ("sector", "risk_parity", 0), ("sector", "risk_parity", 10)]
    assert round(delayed["z_sharpe"].max(), 2) == 3.04
    threshold = _json("block_deflation_2145.json")["equicorrelated_threshold_5pct"]
    assert delayed["z_sharpe"].max() < threshold

    diff = tested.pivot(index=["universe", "strategy", "cost_bps"],
                        columns="execution_lag", values="sharpe_diff")
    change = 12 ** 0.5 * (diff[1] - diff[0]).abs()
    assert {key[:2] for key in change.index[change > 0.05]} == {("u10", "min_variance")}
    assert round(change.max(), 3) == 0.070
    quantum = change.index.get_level_values("strategy").str.startswith("vqa")
    assert round(change[quantum].max(), 3) == 0.026

    smallest = delayed[delayed["strategy"].str.startswith("vqa")].groupby("cost_bps")["p_ledoit_wolf"].min()
    assert smallest.round(4).to_dict() == {0: 0.0093, 10: 0.0107}
    equal = df[df["strategy"] == "equal_weight"].pivot(
        index=["universe", "cost_bps"], columns="execution_lag", values="sharpe")
    fall = equal[0] - equal[1]
    assert (round(fall.min(), 3), round(fall.max(), 3)) == (0.023, 0.074)
