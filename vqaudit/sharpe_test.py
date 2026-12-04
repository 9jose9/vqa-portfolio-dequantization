"""Test on Sharpe differences.

The analysis plan declares the aggregate Sharpe as the primary metric, but up to
this point only differences in mean return were tested. Testing one thing and
declaring another is precisely the kind of oversight this work audits, so it is
corrected here.

The Sharpe ratio is a ratio of moments, so its sampling distribution is not that
of the numerator. The naive standard error underestimates it, and with returns
that are neither normal nor independent it underestimates it still more. The
test of Ledoit and Wolf (2008) is implemented, which addresses both: delta method
over the four moments with a HAC estimator of the long-run variance, and p-value
by studentised circular block bootstrap.

Reference: Ledoit, O. and Wolf, M. (2008). *Robust performance hypothesis testing
with the Sharpe ratio*. Journal of Empirical Finance 15(5), 850-859.
"""
from __future__ import annotations

import numpy as np


def _moments(a: np.ndarray, b: np.ndarray):
    return np.array([a.mean(), b.mean(), (a**2).mean(), (b**2).mean()])


def _sharpe_difference(v: np.ndarray) -> float:
    """f(mu1, mu2, gamma1, gamma2) = s1 - s2, with s = mu / sqrt(gamma - mu^2)."""
    m1, m2, g1, g2 = v
    d1 = np.sqrt(max(g1 - m1**2, 1e-300))
    d2 = np.sqrt(max(g2 - m2**2, 1e-300))
    return float(m1 / d1 - m2 / d2)


def _gradient(v: np.ndarray) -> np.ndarray:
    m1, m2, g1, g2 = v
    d1 = max(g1 - m1**2, 1e-300) ** 1.5
    d2 = max(g2 - m2**2, 1e-300) ** 1.5
    return np.array([g1 / d1, -g2 / d2, -0.5 * m1 / d1, 0.5 * m2 / d2])


def _hac_covariance(y: np.ndarray, bandwidth: int | None = None) -> np.ndarray:
    """Long-run covariance with a Bartlett kernel.

    The default bandwidth follows the usual `T^(1/3)` rule, which is what Ledoit
    and Wolf use as a starting point. With mild serial dependence --which is what
    is observed here, autocorrelations of 0.16 to 0.23-- the exact choice changes
    the result little, and it is left as a parameter so that this can be checked.
    """
    y = np.asarray(y, dtype=float)
    T = len(y)
    if bandwidth is None:
        bandwidth = max(int(np.ceil(T ** (1.0 / 3.0))), 1)

    centred = y - y.mean(axis=0)
    psi = centred.T @ centred / T
    for lag in range(1, bandwidth + 1):
        weight = 1.0 - lag / (bandwidth + 1.0)
        gamma = centred[lag:].T @ centred[:-lag] / T
        psi += weight * (gamma + gamma.T)
    return psi


def sharpe_difference_se(a: np.ndarray, b: np.ndarray, bandwidth: int | None = None) -> float:
    """Standard error of `s_a - s_b` by the delta method with HAC."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    v = _moments(a, b)
    grad = _gradient(v)
    y = np.column_stack([a, b, a**2, b**2])
    psi = _hac_covariance(y, bandwidth)
    variance = float(grad @ psi @ grad) / len(a)
    return float(np.sqrt(max(variance, 0.0)))


def _circular_blocks(T: int, block: int, rng: np.random.Generator) -> np.ndarray:
    """Indices of a circular block resampling of fixed length."""
    n_blocks = int(np.ceil(T / block))
    starts = rng.integers(0, T, size=n_blocks)
    idx = np.concatenate([(s + np.arange(block)) % T for s in starts])
    return idx[:T]


def sharpe_difference_test(
    a: np.ndarray,
    b: np.ndarray,
    n_boot: int = 5000,
    block: int = 6,
    seed: int = 0,
    bandwidth: int | None = None,
) -> dict:
    """Ledoit-Wolf test of `s_a - s_b = 0`.

    The bootstrap is **studentised**: each resample recomputes its own standard
    error and the centred statistic is compared, not the raw difference. Without
    studentising, the bootstrap would inherit the bias of the variance estimator
    and the p-value would be no better than the asymptotic one.

    Circular blocks preserve the serial dependence that observation-by-observation
    resampling would destroy.
    """
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if len(a) != len(b):
        raise ValueError("the two series must be paired")

    observed = _sharpe_difference(_moments(a, b))
    se = sharpe_difference_se(a, b, bandwidth)

    # Degenerate case: zero standard error. It occurs with identical series and
    # must be handled explicitly. If it were let through, the statistic would be
    # NaN, every comparison against it would be false, no resample would count
    # as extreme and the p-value would degenerate to 1/(n+1): the case with NO
    # difference at all would come out significant.
    if not np.isfinite(se) or se <= 0.0:
        return {
            "sharpe_a": float(a.mean() / (a.std(ddof=0) + 1e-300)),
            "sharpe_b": float(b.mean() / (b.std(ddof=0) + 1e-300)),
            "diferencia": observed,
            "error_tipico": 0.0,
            "estadistico": np.nan,
            "p_bootstrap": 1.0 if abs(observed) < 1e-12 else np.nan,
            "n_remuestreos_validos": 0,
            "degenerado": True,
        }

    statistic = observed / se

    rng = np.random.default_rng(seed)
    T = len(a)
    extreme = 0
    valid = 0
    for _ in range(n_boot):
        idx = _circular_blocks(T, block, rng)
        ra, rb = a[idx], b[idx]
        boot_diff = _sharpe_difference(_moments(ra, rb))
        boot_se = sharpe_difference_se(ra, rb, bandwidth)
        if boot_se <= 0:
            continue
        valid += 1
        if abs((boot_diff - observed) / boot_se) >= abs(statistic):
            extreme += 1

    return {
        "sharpe_a": float(a.mean() / a.std(ddof=0)),
        "sharpe_b": float(b.mean() / b.std(ddof=0)),
        "diferencia": observed,
        "error_tipico": se,
        "estadistico": float(statistic),
        "p_bootstrap": float((extreme + 1) / (valid + 1)) if valid else np.nan,
        "n_remuestreos_validos": valid,
        "degenerado": False,
    }
