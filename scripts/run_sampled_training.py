"""Training under sampling noise, on the backtest.

Specified in `PRESPECIFICATION_SAMPLED_TRAINING.md` before it was run. The
finite-shot analysis (`run_finite_shots.py`) sampled the readout with angles
trained on exact expectation values. Here the optimiser sees sampled values as
well: the gradient is taken with the parameter-shift rule from `2n + 1` readout
estimates of `S` shots each, and the trained circuit is read from `S` fresh
shots. Adam, its budget, its step size and its initialisation are those of the
audited configuration.

Design: 2 universes x 2 depolarising levels x 2 shot levels x 16 repetitions,
128 backtests. The references, trained exactly and read exactly or from `S`
shots, are taken from `results/finite_shots_<universe>.csv`.

Before the sweep, the backtest trained with the shift rule on exact readouts is
checked against the exact reference.

Output: `results/sampled_training_<universe>.csv`.

Usage:
    python scripts/run_sampled_training.py
    python scripts/run_sampled_training.py --quick   # sector, three years, writes nothing
    python scripts/run_sampled_training.py --workers 4   # same figures, in parallel
"""
from __future__ import annotations

import multiprocessing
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
from vqaudit.shots import (exact_readout_batch, optimise_with_shift_rule,  # noqa: E402
                           sample_readout_batch)
from vqaudit.weights import equal_weight_fraction, expvals_to_weights  # noqa: E402
from vqaudit.paths import RESULTS_DIR, quiet_third_party_warnings  # noqa: E402

quiet_third_party_warnings()

UNIVERSES = ["sector", "broad"]
NOISE_LEVELS = [0.0, 0.40]
SHOTS = [1024, 4096]
REPETITIONS = 16
SEED_BASE = 2027
COLUMNS = ["equal_weight_share", "realised_turnover", "aggregate_sharpe"]


def moments(window):
    return annual_moments(window.pct_change().dropna().to_numpy(), shrink=False)


def measure(prices, years, weights_fn):
    """One backtest: Sharpe, closeness to 1/N and realised turnover."""
    res = run_years(prices, years, weights_fn, track_drift=True, carry_over=True)
    return {
        "aggregate_sharpe": summarise(res, "")["aggregate_sharpe"],
        "equal_weight_share": float(np.mean(
            [equal_weight_fraction(w) for r in res for w in r.weights.values()])),
        "realised_turnover": float(np.concatenate([r.turnovers for r in res])[1:].mean()),
    }


def exact_weights(p: float):
    """Weights of the configuration trained and read exactly. Cached per window."""
    cache = {}

    def weights(window):
        key = (window.index[0], window.index[-1], len(window))
        if key not in cache:
            mu, cov = moments(window)
            theta = optimise(lambda t: contracted_closed_form(t, p), window.shape[1],
                             mu, cov, budget=100, stepsize=0.01, seed=42).theta
            cache[key] = expvals_to_weights(contracted_closed_form(theta, p))
        return cache[key]

    return weights


def years_of(universe: str, quick: bool) -> list[int]:
    previous = pd.read_csv(RESULTS_DIR / f"finite_shots_{universe}.csv")
    first, last = (int(a) for a in previous["years"].iloc[0].split("-"))
    years = list(range(first, last + 1))
    return years[-3:] if quick else years


def cell(task) -> dict:
    """One backtest trained and read from sampled values. The generator depends
    only on the cell, so the result does not depend on how cells are scheduled."""
    universe, iu, ip, p, shots, r, quick = task
    prices = load(universe)
    exact_at = exact_weights(p)
    rng = np.random.default_rng([SEED_BASE, iu, ip, shots, r])
    distances = []

    def trained(window):
        mu, cov = moments(window)
        estimate = lambda t: sample_readout_batch(t, shots, rng, p)  # noqa: E731
        theta = optimise_with_shift_rule(estimate, window.shape[1], mu, cov)
        w = expvals_to_weights(estimate(theta)[0])
        distances.append(float(np.abs(w - exact_at(window)).sum()))
        return w, False

    measured = measure(prices, years_of(universe, quick), trained)
    return {"strategy": "trained_sampled", "p": p, "shots": shots,
            "repetition": r, "l1_to_exact": float(np.mean(distances)), **measured}


def check(task) -> float:
    """The shift rule on exact readouts must reproduce the exact reference."""
    universe, p = task
    previous = pd.read_csv(RESULTS_DIR / f"finite_shots_{universe}.csv")
    saved = previous[(previous.strategy == "exact") & np.isclose(previous.p, p)].iloc[0]

    def exact_shift(window):
        mu, cov = moments(window)
        theta = optimise_with_shift_rule(lambda t: exact_readout_batch(t, p),
                                         window.shape[1], mu, cov)
        return expvals_to_weights(exact_readout_batch(theta, p)[0]), False

    measured = measure(load(universe), years_of(universe, False), exact_shift)
    return max(abs(measured[c] - saved[c]) for c in COLUMNS)


def sweep(universe: str, iu: int, quick: bool, pool) -> tuple[pd.DataFrame, float]:
    repetitions = 2 if quick else REPETITIONS
    t0 = time.time()
    discrepancy = 0.0 if quick else max(pool.map(check, [(universe, p) for p in NOISE_LEVELS]))
    tasks = [(universe, iu, ip, p, shots, r, quick)
              for ip, p in enumerate(NOISE_LEVELS) for shots in SHOTS
              for r in range(repetitions)]
    rows = []
    for k, row in enumerate(pool.imap(cell, tasks), 1):
        rows.append(row)
        print(f"{universe}: {k}/{len(tasks)} backtests, {time.time() - t0:.0f} s", flush=True)
    df = pd.DataFrame(rows)
    years = years_of(universe, quick)
    df.insert(1, "years", f"{years[0]}-{years[-1]}")
    return df, discrepancy


def predictions(universe: str, df: pd.DataFrame) -> None:
    previous = pd.read_csv(RESULTS_DIR / f"finite_shots_{universe}.csv")
    exact = previous[previous.strategy == "exact"].set_index("p")
    readout = (previous[previous.strategy == "sampled"]
               .groupby(["p", "shots"])[COLUMNS].mean())
    means = df.groupby(["p", "shots"])[COLUMNS + ["l1_to_exact"]].mean()
    print()
    print(f"PREDICTIONS, {universe}")
    print(means.round(4).to_string())
    strong = means.loc[0.40]
    print("  1. p = 0.40: closeness >= 0.90 at both shot levels:",
          bool((strong.equal_weight_share >= 0.90).all()),
          strong.equal_weight_share.round(4).tolist())
    comparison = {(p, s): (round(means.loc[(p, s), "realised_turnover"], 4),
                            round(readout.loc[(p, s), "realised_turnover"], 4))
                   for p in NOISE_LEVELS for s in SHOTS}
    print("  2. turnover not below the readout-only reference in every cell:",
          all(a >= b for a, b in ((means.loc[k, "realised_turnover"],
                                   readout.loc[k, "realised_turnover"]) for k in comparison)),
          comparison)
    print("  3. turnover lower at 4,096 than at 1,024 shots at each noise level:",
          {p: bool(means.loc[(p, 4096), "realised_turnover"]
                   < means.loc[(p, 1024), "realised_turnover"]) for p in NOISE_LEVELS})
    deviation = (strong.aggregate_sharpe - exact.loc[0.40, "aggregate_sharpe"]).abs()
    print("  4. p = 0.40: Sharpe within 0.02 of exact at both shot levels:",
          bool((deviation < 0.02).all()), deviation.round(4).tolist(),
          "exact", round(exact.loc[0.40, "aggregate_sharpe"], 4))
    print("  no prediction, p = 0: Sharpe", means.loc[0.0].aggregate_sharpe.round(4).tolist(),
          "exact", round(exact.loc[0.0, "aggregate_sharpe"], 4))


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true",
                    help="reduced run that writes nothing")
    ap.add_argument("--workers", type=int, default=1,
                    help="number of worker processes")
    args = ap.parse_args()
    quick = args.quick
    workers = args.workers
    pool = multiprocessing.Pool(workers)
    for iu, universe in enumerate(UNIVERSES[:1] if quick else UNIVERSES):
        df, discrepancy = sweep(universe, iu, quick, pool)
        if quick:
            print(df.groupby(["p", "shots"])[COLUMNS + ["l1_to_exact"]].mean().round(4))
            print("--quick mode: no file is written")
            continue
        print(f"{universe}: shift rule on exact readouts against the exact reference, "
              f"max discrepancy {discrepancy:.2e}")
        df.to_csv(RESULTS_DIR / f"sampled_training_{universe}.csv", index=False)
        predictions(universe, df)


if __name__ == "__main__":
    main()
