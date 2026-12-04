"""Which portfolios the readout of the audited study actually reaches.

The simplex argument bounds the circuit FROM ABOVE: its output is a point of
`Delta^{n-1}` and `n-1` classical numbers reproduce it, hence there is no
expressivity advantage. The converse --that the circuit reaches any portfolio--
does not follow, and is false.

From the closed form, `|<Z_k>| = prod_{i<=k} |cos theta_i|` is a product of
factors in [0,1] and therefore **non-increasing in k**. The readout is confined
to

    R = { z : |z_1| >= |z_2| >= ... >= |z_n| }

and every z in R is reached, with `cos theta_1 = z_1` and
`cos theta_k = z_k/z_{k-1}`. The containment is exact, not a bound.

Under the weight map `w propto (1-z)/2`, writing `u_i = (1-z_i)/2` and
`c = sum u_i`, we have `u = c*w`, and the condition is that `|c*w_i - 1/2|` be
non-increasing. Squaring each consecutive pair and cancelling `c>0`:

    (w_i - w_{i+1}) * [ c*(w_i + w_{i+1}) - 1 ] >= 0

Each consecutive pair imposes a HALF-LINE on a single scalar `c`. A portfolio
is reachable if and only if the `n-1` half-lines intersect. With `n-1`
constraints and a single degree of freedom the system is overdetermined, and
that is why the reachable fraction collapses with `n`.
"""
from __future__ import annotations

import numpy as np

# FIXED, declared tolerance. It matters: some portfolios have a feasible
# interval that degenerates to a point (L == U), and without fixing it the count
# of reachable windows jitters with the order of floating-point operations.
TOL = 1e-9


def feasible_interval(weights: np.ndarray) -> tuple[float, float]:
    """Interval `[L, U]` of scales `c` that make `weights` reachable.

    Empty (``L > U``) if the portfolio is not reachable. The width ``U - L``
    measures how much margin there is, and is zero exactly in knife-edge cases.
    """
    w = np.asarray(weights, dtype=float)
    if w.ndim != 1 or len(w) < 2:
        raise ValueError("at least two weights are required")
    if np.any(w < 0) or not np.isfinite(w).all():
        raise ValueError("weights must be finite and non-negative")

    diff = w[:-1] - w[1:]
    summ = w[:-1] + w[1:]

    lo, hi = 0.0, 1.0 / w.max()
    if np.any(diff > TOL):
        lo = max(lo, float((1.0 / summ[diff > TOL]).max()))
    if np.any(diff < -TOL):
        hi = min(hi, float((1.0 / summ[diff < -TOL]).min()))
    return lo, hi


def is_reachable(weights: np.ndarray) -> bool:
    """Whether the cumulative-product readout reaches `weights` exactly."""
    lo, hi = feasible_interval(weights)
    return lo <= hi + TOL


def are_reachable(weights: np.ndarray) -> np.ndarray:
    """`is_reachable` over an `(m, n)` batch of portfolios, vectorised.

    Needed because the fractions in the table are of the order of `1e-5` and
    estimating them requires millions of draws: a Python loop cannot get there.
    The test checks that it agrees with the scalar version.
    """
    w = np.atleast_2d(np.asarray(weights, dtype=float))
    diff = w[:, :-1] - w[:, 1:]
    inv = 1.0 / (w[:, :-1] + w[:, 1:])
    lo = np.where(diff > TOL, inv, 0.0).max(axis=1)
    hi = np.minimum(np.where(diff < -TOL, inv, np.inf).min(axis=1),
                    1.0 / w.max(axis=1))
    return lo <= hi + TOL


def wilson_interval(hits: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson interval. Used because it still makes sense with 0 hits,
    which is the case for `n >= 12`, where the normal interval would give `[0, 0]`
    and assert an impossibility that sampling does not establish."""
    p = hits / n
    den = 1.0 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, centre - half), centre + half


def reachable_fraction(n: int, n_draws: int = 2_000_000, seed: int = 0,
                       chunk: int = 200_000) -> tuple[float, float, float]:
    """Reachable fraction of the simplex, with its 95 % interval.

    It is the figure in the paper's table: 0.54 at n=3, 3.50e-5 at n=9, and no
    draw reachable from n=12 --- which BOUNDS the fraction to below 2e-6, it
    does not establish that it is zero.
    """
    rng = np.random.default_rng(seed)
    hits = 0
    done = 0
    while done < n_draws:
        size = min(chunk, n_draws - done)
        hits += int(are_reachable(rng.dirichlet(np.ones(n), size=size)).sum())
        done += size
    lo, hi = wilson_interval(hits, n_draws)
    return hits / n_draws, lo, hi


def is_reachable_bruteforce(weights: np.ndarray, n_grid: int = 200_000) -> bool:
    """The same question by direct grid search over `c`.

    It exists so as not to depend on the algebraic manipulation: if the closed
    criterion had a sign error, this route would not share it.

    **The comparison is made without slack, and the grid does not start at
    zero.** As `c` tends to zero all the `|c w_i - 1/2|` tend to 1/2, so the
    differences vanish like `O(c)`: any ABSOLUTE tolerance then declares almost
    any portfolio reachable. The limit `c -> 0` is not reachable, it is
    degenerate --- there `u -> 0` and the weight vector ceases to be defined.
    """
    w = np.asarray(weights, dtype=float)
    hi = 1.0 / w.max()
    cs = np.linspace(hi * 1e-6, hi, n_grid)
    u = np.abs(np.outer(cs, w) - 0.5)
    return bool(np.any(np.all(np.diff(u, axis=1) <= 0.0, axis=1)))


def reachable_fraction_bruteforce(n: int, n_draws: int = 2_000, seed: int = 0,
                                  n_grid: int = 200_000) -> float:
    """The fraction by the grid route. Several orders of magnitude slower,
    so it serves to validate, not to estimate the small fractions."""
    rng = np.random.default_rng(seed)
    draws = rng.dirichlet(np.ones(n), size=n_draws)
    return float(np.mean([is_reachable_bruteforce(w, n_grid) for w in draws]))
