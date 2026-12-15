"""How many configurations have been tried, and what that does to the best result.

Holm controls the familywise error within a declared comparison. It does not
control the search: this work has evaluated universes, seeds, budgets, ansatze,
entanglers, cost levels and hundreds of permutations, all on the SAME months.
The best result of such a search beats chance even when there is no effect,
and that is why it has to be deflated.

The idea is that of the Deflated Sharpe Ratio of Bailey and López de Prado
(2014), adapted here to the paired comparison against 1/N: instead of asking
whether the best observed statistic exceeds the threshold of a single test, we
ask whether it exceeds the **maximum expected by chance** given N correlated
configurations.

The correlation is not assumed: it is estimated from the monthly series of the
configurations themselves, which are available because all of them see the
same months.
"""
from __future__ import annotations

import numpy as np
from scipy import stats

EULER = 0.5772156649015329


def expected_max_independent(n_trials: int) -> float:
    """Expected maximum of `n` independent standard normals.

    Bailey and López de Prado approximation, exact up to o(1) and very good
    already for n of the order of ten.
    """
    if n_trials < 2:
        return 0.0
    a = stats.norm.ppf(1.0 - 1.0 / n_trials)
    b = stats.norm.ppf(1.0 - 1.0 / (n_trials * np.e))
    return float((1.0 - EULER) * a + EULER * b)


def prob_max_below(z: float, n_trials: int, rho: float = 0.0, n_nodes: int = 96) -> float:
    """`P(max of n equicorrelated normals <= z)`.

    With correlation `rho` the configurations share a common factor, so the
    maximum behaves as if there were fewer trials than there are. Ignoring it
    would over-deflate and turn the correction into an arbitrary penalty.

    The integral over the common factor uses Gauss-Hermite quadrature
    (probabilists' version), and logarithms are accumulated so that a large `n`
    does not overflow.
    """
    if not 0.0 <= rho < 1.0:
        raise ValueError("rho must lie in [0, 1)")
    if n_trials < 1:
        raise ValueError("at least one configuration is required")
    if rho == 0.0:
        return float(np.exp(n_trials * stats.norm.logcdf(z)))

    nodes, weights = np.polynomial.hermite_e.hermegauss(n_nodes)
    weights = weights / np.sqrt(2.0 * np.pi)
    inner = (z - np.sqrt(rho) * nodes) / np.sqrt(1.0 - rho)
    return float(np.sum(weights * np.exp(n_trials * stats.norm.logcdf(inner))))


def deflated_pvalue(z_observed: float, n_trials: int, rho: float = 0.0) -> float:
    """Probability of observing a maximum this large by chance with `n` trials."""
    return float(1.0 - prob_max_below(z_observed, n_trials, rho))


def critical_z(n_trials: int, rho: float = 0.0, level: float = 0.05,
               lo: float = 0.0, hi: float = 12.0) -> float:
    """Threshold the best statistic must exceed after deflation."""
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if prob_max_below(mid, n_trials, rho) < 1.0 - level:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def average_correlation(series: dict[str, np.ndarray] | np.ndarray) -> float:
    """Mean off-diagonal correlation between configurations.

    Takes the monthly series of each configuration. Estimating it is preferable
    to assuming it: here the configurations share universe and period, so the
    correlation is high and assuming independence would over-deflate.
    """
    matrix = np.column_stack(list(series.values())) if isinstance(series, dict) \
        else np.asarray(series, dtype=float)
    if matrix.shape[1] < 2:
        return 0.0
    corr = np.corrcoef(matrix, rowvar=False)
    off = corr[~np.eye(len(corr), dtype=bool)]
    return float(np.clip(np.nanmean(off), 0.0, 0.999))


def effective_trials(n_trials: int, rho: float) -> float:
    """Equivalent number of independent trials.

    Defined as the `m` whose expected maximum under independence equals the
    expected maximum of `n` trials with correlation `rho`. This is the figure to
    report: saying "400 configurations were tried" exaggerates if they all
    measure almost the same thing.
    """
    if n_trials < 2:
        return float(n_trials)
    target = critical_z(n_trials, rho, level=0.5)
    lo, hi = 1.0, float(n_trials)
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if expected_max_independent(int(round(mid))) < target:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


# --------------------------------------------------------------------------
# Version without assuming equicorrelation
# --------------------------------------------------------------------------

def empirical_max_distribution(
    correlation: np.ndarray,
    n_configs: int,
    n_draws: int = 40_000,
    seed: int = 0,
) -> np.ndarray:
    """Distribution of the maximum under the null using the REAL correlation.

    `prob_max_below` assumes all configurations are equally correlated with one
    another, which is a convenient but false approximation: the seeds of one
    method resemble each other far more than they resemble a different method.
    Here the approximation is replaced by direct simulation from the observed
    matrix.

    When more configurations are counted than series are available --which is
    the case, 2,145 against 45 in the final analysis-- the observed block structure is replicated
    until `n_configs` is reached, which preserves the heterogeneity of the
    correlation instead of flattening it to its mean.
    """
    corr = np.asarray(correlation, dtype=float)
    k = len(corr)
    if n_configs < k:
        corr = corr[:n_configs, :n_configs]
        k = n_configs

    # The DIAGONAL blocks receive the observed correlation, which preserves
    # its internal heterogeneity. The off-diagonal ones receive the mean
    # correlation between configurations.
    #
    # It is important not to use `np.kron(ones, corr)` here: that construction
    # puts `corr[a, a] = 1` in the off-diagonal blocks, that is, it creates
    # PERFECTLY correlated copies, and then the effective number of trials
    # stays pinned at `k` however many configurations are declared. The
    # threshold came out flat in n and the deflation would have been too
    # lenient.
    off_mean = float(corr[~np.eye(k, dtype=bool)].mean()) if k > 1 else 0.0
    reps = int(np.ceil(n_configs / k))
    big = np.full((reps * k, reps * k), off_mean)
    for i in range(reps):
        big[i * k:(i + 1) * k, i * k:(i + 1) * k] = corr
    np.fill_diagonal(big, 1.0)
    big = big[:n_configs, :n_configs]

    # Projection onto the PSD cone: replicating blocks can leave it.
    eigenvalues, vectors = np.linalg.eigh(big)
    eigenvalues = np.maximum(eigenvalues, 1e-10)
    factor = vectors * np.sqrt(eigenvalues)

    rng = np.random.default_rng(seed)
    maxima = np.empty(n_draws)
    chunk = max(1, 2_000_000 // n_configs)
    done = 0
    while done < n_draws:
        size = min(chunk, n_draws - done)
        draws = rng.standard_normal((size, n_configs)) @ factor.T
        draws /= np.sqrt(np.diag(big))
        maxima[done:done + size] = draws.max(axis=1)
        done += size
    return maxima


def empirical_deflated_pvalue(z_observed: float, maxima: np.ndarray) -> float:
    """Deflated p-value from the simulated distribution of the maximum."""
    return float((np.asarray(maxima) >= z_observed).mean())


def empirical_critical_z(maxima: np.ndarray, level: float = 0.05) -> float:
    return float(np.quantile(np.asarray(maxima), 1.0 - level))


def pairwise_correlation_matrix(series: dict) -> "tuple[np.ndarray, list[str]]":
    """Correlation matrix between configurations of **different length**.

    `average_correlation` stacks the series into a matrix, which requires all of
    them to have the same number of months. As soon as universes are crossed this
    no longer holds --u5 starts in 2018 and sector in 2004-- and it fails with
    a dimension `ValueError`. That failure was present from the start and meant
    that the deflation **across universes was never computed**: the CSV was
    written before the accounting block, so only the printed summary was lost.

    Here the series are aligned by date and correlated pairwise over the months
    both share, which is what is appropriate: two arms from different universes
    do compete over the calendar they overlap, and assuming them uncorrelated
    would over-deflate.

    Takes `{name: pandas.Series indexed by date}`.
    """
    import pandas as pd

    frame = pd.DataFrame(series)
    corr = frame.corr(min_periods=12).to_numpy(dtype=float)
    # Pairs without enough overlap end up NaN. They are treated as uncorrelated,
    # which is the conservative hypothesis: it lowers the mean correlation and
    # therefore RAISES the threshold.
    corr = np.nan_to_num(corr, nan=0.0)
    np.fill_diagonal(corr, 1.0)
    return corr, list(frame.columns)


def average_off_diagonal(corr: np.ndarray) -> float:
    """Mean off-diagonal correlation of an already computed matrix."""
    corr = np.asarray(corr, dtype=float)
    if len(corr) < 2:
        return 0.0
    off = corr[~np.eye(len(corr), dtype=bool)]
    return float(np.clip(np.nanmean(off), 0.0, 0.999))
