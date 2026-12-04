"""What effect we could have detected.

Without this, "there is no advantage" and "we cannot see it" get confused, and
they are very different claims. A paper that concludes a method adds nothing
must say what size of effect it would have detected with the data it has.

The calculation is done on the statistic already used --the Sharpe difference
with Ledoit-Wolf standard error-- and against the two relevant thresholds: the
nominal one, and the one deflated for the search. The difference between them
is a result in itself, because it quantifies what accounting for multiplicity
costs.
"""
from __future__ import annotations

import numpy as np
from scipy import stats

from vqaudit.sharpe_test import sharpe_difference_se


def minimum_detectable_sharpe(
    a: np.ndarray,
    b: np.ndarray,
    threshold: float,
    power: float = 0.80,
) -> float:
    """Smallest Sharpe difference detectable at the requested power.

    The usual normal approximation is used: for the statistic to exceed the
    threshold with probability `power`, the true effect must be at least
    `(threshold + z_power) * se`.
    """
    se = sharpe_difference_se(a, b)
    return float((threshold + stats.norm.ppf(power)) * se)


def power_at(effect: float, se: float, threshold: float) -> float:
    """Probability of exceeding the threshold if the true effect is `effect`."""
    return float(stats.norm.sf(threshold - effect / se))


def months_required(
    effect: float,
    se: float,
    n_months: int,
    threshold: float,
    power: float = 0.80,
) -> float:
    """Months required to detect `effect` at the requested power.

    The standard error scales as `1/sqrt(T)`, so the observed one is rescaled.
    It is an extrapolation and must be read as such: it assumes that the
    dependence structure and the moments hold, which need not happen over
    another twenty years of market.
    """
    needed_se = effect / (threshold + stats.norm.ppf(power))
    if needed_se <= 0:
        return np.inf
    return float(n_months * (se / needed_se) ** 2)


def summarise(a: np.ndarray, b: np.ndarray, thresholds: dict[str, float],
              power: float = 0.80) -> dict:
    """Summary for one comparison, against several thresholds."""
    se = sharpe_difference_se(a, b)
    observed = (a.mean() / a.std(ddof=0)) - (b.mean() / b.std(ddof=0))
    out = {
        "meses": int(len(a)),
        "diferencia_observada": float(observed),
        "error_tipico": float(se),
        "z_observado": float(observed / se) if se > 0 else np.nan,
    }
    for name, threshold in thresholds.items():
        out[f"mde_{name}"] = (threshold + stats.norm.ppf(power)) * se
        out[f"potencia_{name}"] = power_at(observed, se, threshold)
        out[f"meses_para_lo_observado_{name}"] = months_required(
            abs(observed), se, len(a), threshold, power)
    return out
