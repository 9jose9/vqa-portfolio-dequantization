"""Paired tests and multiple-comparison control.

All strategies are evaluated on the SAME windows and the same months, so the
comparisons are paired by construction and must be treated as such: an unpaired
test would throw away the variance reduction the design already gives for free
and would inflate the standard errors.

Multiple-comparison control is not decoration. The audited study reports three
universes by two methods by five years and narrates the best cell; without
correction, finding a favourable cell is not evidence of anything.
"""
from __future__ import annotations

import numpy as np
from scipy import stats


def paired_test(a: np.ndarray, b: np.ndarray) -> dict:
    """Paired test on the difference in monthly returns."""
    d = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    n = len(d)
    se = d.std(ddof=1) / np.sqrt(n)
    t = float(d.mean() / se) if se > 0 else np.nan
    return {
        "n": n,
        "mean_difference": float(d.mean()),
        "standard_error": float(se),
        "t": t,
        "p": float(2 * stats.t.sf(abs(t), n - 1)) if np.isfinite(t) else np.nan,
        "ci95": (float(d.mean() - 1.96 * se), float(d.mean() + 1.96 * se)),
    }


def holm_bonferroni(pvalues: dict[str, float], level: float = 0.05) -> dict:
    """Holm-Bonferroni: controls the familywise error rate without assuming
    independence, which is essential here because the strategies share the same
    data and their tests are strongly correlated."""
    items = sorted(pvalues.items(), key=lambda kv: kv[1])
    m = len(items)
    out, rejected_so_far = {}, True
    for rank, (name, p) in enumerate(items):
        threshold = level / (m - rank)
        rejected_so_far = rejected_so_far and (p <= threshold)
        out[name] = {"p": p, "threshold": threshold, "rejects": rejected_so_far}
    return out


def stationary_bootstrap_ci(d: np.ndarray, n_boot: int = 5000,
                            block: float = 6.0, seed: int = 0, alpha: float = 0.05):
    """Politis-Romano stationary bootstrap interval.

    The monthly returns of a strategy are autocorrelated, so resampling
    observation by observation would give intervals that are too narrow. A
    geometric block of mean length `block` preserves local dependence.
    """
    d = np.asarray(d, dtype=float)
    n = len(d)
    rng = np.random.default_rng(seed)
    p = 1.0 / block

    means = np.empty(n_boot)
    for b in range(n_boot):
        idx = np.empty(n, dtype=int)
        i = rng.integers(n)
        for t in range(n):
            idx[t] = i
            i = rng.integers(n) if rng.random() < p else (i + 1) % n
        means[b] = d[idx].mean()
    return float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


def sharpe_standard_error(returns: np.ndarray, periods_per_year: int = 12) -> float:
    """Standard error of the Sharpe ratio (Lo, 2002), which the audited study never
    reports.

    With twelve monthly observations the standard error of the annualised Sharpe
    is of the order of one, so a Sharpe of 5.63 estimated over one year
    distinguishes nothing.
    """
    r = np.asarray(returns, dtype=float)
    n = len(r)
    sr = r.mean() / (r.std(ddof=1) + 1e-12)
    return float(np.sqrt((1 + 0.5 * sr**2) / n) * np.sqrt(periods_per_year))


def holm_by_family(pvalues: dict[str, dict[str, float]], level: float = 0.05) -> dict:
    """Holm-Bonferroni applied **per family**, as the plan declares.

    `ANALYSIS_PLAN.md` fixes family = universe: the arms of a universe are
    corrected against one another and not against those of another, because they
    are the ones competing over the same months. Correcting everything together
    would be more conservative but would answer a different question.

    It exists because Holm was declared on the primary metric --the aggregate
    Sharpe-- but was applied only to the secondary one, the mean return
    difference, in `run_backtest`. Declaring one test and running another is
    exactly the oversight this work audits.

    Takes `{family: {arm: p}}` and returns `{family: {arm: {...}}}`.
    """
    return {family: holm_bonferroni(ps, level) for family, ps in pvalues.items()}
