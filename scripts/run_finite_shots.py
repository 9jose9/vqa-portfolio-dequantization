"""Finite sampling of the readout, on the backtest.

Specified in `PRESPECIFICATION_FINITE_SHOTS.md` before it was run. The noise
sweep shows that depolarising noise moves the portfolio towards 1/N while the
Sharpe ratio changes little; every figure there uses exact expectation values.
Here the readout is estimated from a finite number of shots, with the angles
trained on the exact readout as in `run_noise_sweep.py`, and the question is
whether the movement towards 1/N and the low turnover survive.

Sampling is exact and needs no simulator (`vqaudit/shots.py`). Training under
sampling noise is not studied.

Design: 2 universes x 3 depolarising levels x 4 shot levels x 16 repetitions,
384 backtests. The angles depend only on the window and on the depolarising
level, so they are trained once and reused by every repetition.

Before the sweep, the backtest with exact expectation values is checked against
`results/noise_sweep_<universe>.csv`.

Output: `results/finite_shots_<universe>.csv`.

Usage:
    python scripts/run_finite_shots.py
    python scripts/run_finite_shots.py --quick   # sector, three years, writes nothing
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

from vqaudit.backtest import run_years, summarise  # noqa: E402
from vqaudit.baselines import annual_moments  # noqa: E402
from vqaudit.data import load  # noqa: E402
from vqaudit.noise import contracted_closed_form  # noqa: E402
from vqaudit.optimise import optimise  # noqa: E402
from vqaudit.shots import sample_readout  # noqa: E402
from vqaudit.strategies import baseline_strategy  # noqa: E402
from vqaudit.weights import equal_weight_fraction, expvals_to_weights  # noqa: E402
from vqaudit.paths import RESULTS_DIR, quiet_third_party_warnings  # noqa: E402

quiet_third_party_warnings()

UNIVERSES = ["sector", "broad"]
NOISE_LEVELS = [0.0, 0.05, 0.40]
SHOTS = [256, 1024, 4096, 16384]
REPETITIONS = 16
SEED_BASE = 2026


def angles_per_window(p: float):
    """Angles of the audited configuration, trained on the exact readout at
    depolarising level `p`. Cached per window."""
    cache = {}

    def angles(window):
        key = (window.index[0], window.index[-1], len(window))
        if key not in cache:
            rets = window.pct_change().dropna()
            mu, cov = annual_moments(rets.to_numpy(), shrink=False)
            cache[key] = optimise(lambda t: contracted_closed_form(t, p), window.shape[1],
                                    mu, cov, budget=100, stepsize=0.01, seed=42).theta
        return cache[key]

    return angles


def measure(prices, years, weights_fn):
    """One backtest: Sharpe, closeness to 1/N and realised turnover."""
    res = run_years(prices, years, weights_fn, track_drift=True, carry_over=True)
    return {
        "aggregate_sharpe": summarise(res, "")["aggregate_sharpe"],
        "equal_weight_share": float(np.mean(
            [equal_weight_fraction(w) for r in res for w in r.weights.values()])),
        "realised_turnover": float(np.concatenate([r.turnovers for r in res])[1:].mean()),
    }


def sweep(universe: str, iu: int, quick: bool) -> tuple[pd.DataFrame, float]:
    previous = pd.read_csv(RESULTS_DIR / f"noise_sweep_{universe}.csv")
    prices = load(universe)
    years = list(range(2025 - int(previous["years"].iloc[0]), 2025))
    if quick:
        years = years[-3:]
    repetitions = 2 if quick else REPETITIONS

    rows = [{"strategy": "equal_weight", "p": np.nan, "shots": np.nan,
              "repetition": np.nan, "l1_to_exact": np.nan,
              **measure(prices, years, baseline_strategy("equal_weight"))}]
    discrepancy = 0.0
    for ip, p in enumerate(NOISE_LEVELS):
        t0 = time.time()
        angles = angles_per_window(p)

        def exact(window, p=p, angles=angles):
            return expvals_to_weights(contracted_closed_form(angles(window), p)), False

        row = {"strategy": "exact", "p": p, "shots": np.nan, "repetition": np.nan,
                "l1_to_exact": 0.0, **measure(prices, years, exact)}
        rows.append(row)
        if not quick:
            saved = previous[np.isclose(previous["p"], p)].iloc[0]
            discrepancy = max(
                discrepancy,
                abs(row["aggregate_sharpe"] - saved["aggregate_sharpe"]),
                abs(row["equal_weight_share"] - saved["equal_weight_share"]))

        for shots in SHOTS:
            for r in range(repetitions):
                rng = np.random.default_rng([SEED_BASE, iu, ip, shots, r])
                distances = []

                def sampled(window, p=p, angles=angles, rng=rng, distances=distances,
                               shots=shots):
                    theta = angles(window)
                    w = expvals_to_weights(sample_readout(theta, shots, rng, p))
                    w_exact = expvals_to_weights(contracted_closed_form(theta, p))
                    distances.append(float(np.abs(w - w_exact).sum()))
                    return w, False

                measured = measure(prices, years, sampled)
                rows.append({"strategy": "sampled", "p": p, "shots": shots,
                              "repetition": r, "l1_to_exact": float(np.mean(distances)),
                              **measured})
        print(f"{universe}: p = {p:g} done, {time.time() - t0:.0f} s", flush=True)

    df = pd.DataFrame(rows)
    df.insert(1, "years", f"{years[0]}-{years[-1]}")
    return df, discrepancy


def summary_table(df: pd.DataFrame) -> pd.DataFrame:
    m = df[df.strategy == "sampled"]
    columns = ["equal_weight_share", "realised_turnover", "aggregate_sharpe", "l1_to_exact"]
    mean = m.groupby(["p", "shots"])[columns].mean()
    dev = m.groupby(["p", "shots"])[columns[:3]].std(ddof=1).add_suffix("_sd")
    return mean.join(dev)


def predictions(df: pd.DataFrame) -> None:
    ex = df[df.strategy == "exact"].set_index("p")
    ew = df[df.strategy == "equal_weight"].iloc[0]
    r = summary_table(df)
    frac0 = r.loc[0.0, "equal_weight_share"]
    frac4 = r.loc[0.40, "equal_weight_share"]
    print(f"  1. p = 0: closeness never above exact + 0.005: "
          f"{bool((frac0 <= ex.loc[0.0, 'equal_weight_share'] + 0.005).all())} "
          f"(exact {ex.loc[0.0, 'equal_weight_share']:.4f}; "
          f"sampled {' '.join(f'{v:.4f}' for v in frac0)})")
    print(f"  2. p = 0.40: closeness below exact at every level: "
          f"{bool((frac4 < ex.loc[0.40, 'equal_weight_share']).all())}; "
          f"increasing with shots: {bool(np.all(np.diff(frac4.to_numpy()) > 0))} "
          f"(exact {ex.loc[0.40, 'equal_weight_share']:.4f}; "
          f"sampled {' '.join(f'{v:.4f}' for v in frac4)})")
    falls = {p: bool(np.all(np.diff(r.loc[p, "realised_turnover"].to_numpy()) < 0))
           for p in NOISE_LEVELS}
    t4 = r.loc[0.40, "realised_turnover"]
    print(f"  3. turnover falls with shots at each noise level: {falls}; "
          f"at p = 0.40 above equal weight ({ew.realised_turnover:.4f}) at every level: "
          f"{bool((t4 > ew.realised_turnover).all())} "
          f"(sampled {' '.join(f'{v:.4f}' for v in t4)})")
    inside = {}
    for p in NOISE_LEVELS:
        d = (r.loc[p, "aggregate_sharpe"].loc[[4096, 16384]] - ex.loc[p, "aggregate_sharpe"]).abs()
        inside[p] = (bool((d < 0.02).all()), round(float(d.max()), 4))
    print(f"  4. Sharpe within 0.02 of exact at 4,096 and 16,384 shots: {inside}")


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true",
                    help="reduced run that writes nothing")
    args = ap.parse_args()
    quick = args.quick
    for iu, universe in enumerate(UNIVERSES):
        if quick and universe != "sector":
            continue
        df, discrepancy = sweep(universe, iu, quick)
        print()
        print(f"UNIVERSE {universe}, {df['years'].iloc[0]}")
        if not quick:
            print(f"  reproduction of noise_sweep_{universe}.csv with exact expectation "
                  f"values: max discrepancy {discrepancy:.2e}")
        print(df[df.strategy != "sampled"].drop(columns=["shots", "repetition"])
              .to_string(index=False, float_format=lambda v: f"{v:.4f}"))
        print(summary_table(df).to_string(float_format=lambda v: f"{v:.4f}"))
        if quick:
            print("(--quick: nothing written, predictions not judged)")
            continue
        print("PREDICTIONS")
        predictions(df)
        df.to_csv(RESULTS_DIR / f"finite_shots_{universe}.csv", index=False)
        print(f"written results/finite_shots_{universe}.csv")
        print()


if __name__ == "__main__":
    main()
