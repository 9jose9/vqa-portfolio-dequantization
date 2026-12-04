"""How far the simplex argument reaches, and where it stops.

The argument is sometimes stated as if it depended on the readout being "one
qubit, one weight". It does not. The correct version is stronger and simpler:

> **The bottleneck is the output, not the readout.** If what the procedure
> delivers is a vector of portfolio weights, then it delivers a point of the
> (n-1)-dimensional simplex, and the simplex is fully parametrised by n-1 real
> numbers. It does not matter how many observables are measured, of what order,
> or how they are combined: the destination is the same set.

So a circuit that measures the n values `<Z_i>`, another that also measures the
n(n-1)/2 values `<Z_i Z_j>`, and another that uses amplitudes, **cannot differ
in expressivity**: all three reach at most the simplex, and a classical
parametrisation with n-1 parameters already reaches all of it.

This module implements several readouts to make that claim verifiable, and to
delimit by contrast the case that does fall outside.

**What DOES fall outside.** Formulations in which the device delivers not a
weight vector but a **sample from a distribution over discrete portfolios**:
cardinality-constrained selection posed as a QUBO and solved with QAOA. There
the object is combinatorial, the corresponding classical problem is NP-hard,
and the argument of this module does not apply. It is the route where a quantum
advantage could exist, and so it is worth stating precisely that this work does
not rule it out.
"""
from __future__ import annotations

import numpy as np

from vqaudit.fast import closed_form_batch, weights_batch
from vqaudit.weights import softmax_weights

EPS = 1e-12


def readout_single_z(theta: np.ndarray) -> np.ndarray:
    """n one-body observables. It is the readout of the standard construction."""
    return weights_batch(closed_form_batch(np.atleast_2d(theta)))


def readout_with_pairwise(theta: np.ndarray) -> np.ndarray:
    """n + n(n-1)/2 observables: the one-body ones and all the two-body ones.

    It measures far more information about the state. It still delivers n weights.
    """
    theta = np.atleast_2d(theta)
    z = closed_form_batch(theta)
    # <Z_i Z_j> for the product state after the rotations and the chain. The
    # corresponding closed form is used: the cumulative product between i+1 and j.
    n = theta.shape[1]
    raw = (1.0 - z) / 2.0
    for i in range(n):
        for j in range(i + 1, n):
            zz = np.cumprod(np.cos(theta[:, i + 1:j + 1]), axis=1)[:, -1]
            raw[:, j] += 0.25 * (1.0 - zz) / max(n - 1, 1)
    raw = np.clip(raw, 0.0, None)
    total = raw.sum(axis=1, keepdims=True)
    return np.where(total > EPS, raw / np.where(total > EPS, total, 1.0), 1.0 / n)


def readout_amplitudes(theta: np.ndarray) -> np.ndarray:
    """Weights as squared amplitudes of an n-dimensional state.

    It is the most "quantum" encoding possible for this problem: the
    probabilities of a normalised state are by construction a point of the
    simplex. And that is exactly the point.
    """
    theta = np.atleast_2d(theta)
    amplitudes = np.cos(theta)
    probabilities = amplitudes**2
    total = probabilities.sum(axis=1, keepdims=True)
    n = theta.shape[1]
    return np.where(total > EPS, probabilities / np.where(total > EPS, total, 1.0),
                    1.0 / n)


READOUTS = {
    "un_cuerpo": readout_single_z,
    "con_pares": readout_with_pairwise,
    "amplitudes": readout_amplitudes,
}


def reaches(target: np.ndarray, readout, n_restarts: int = 40,
            n_steps: int = 400, seed: int = 0) -> float:
    """Minimum L1 distance a readout manages to get to `target`.

    The distance is optimised directly with many restarts, so that the result
    does not depend on a single unlucky starting point. It is the operational
    measure of "which portfolios this readout reaches".
    """
    rng = np.random.default_rng(seed)
    n = len(target)
    best = np.inf
    for _ in range(n_restarts):
        theta = rng.normal(size=n)
        step = 0.05
        current = float(np.abs(readout(theta)[0] - target).sum())
        for _ in range(n_steps):
            candidate = theta + rng.normal(scale=step, size=n)
            value = float(np.abs(readout(candidate)[0] - target).sum())
            if value < current:
                theta, current = candidate, value
            else:
                step *= 0.995
        best = min(best, current)
    return best


def reaches_classically(target: np.ndarray) -> float:
    """The classical reference: softmax reaches any portfolio exactly."""
    return float(np.abs(softmax_weights(np.log(np.maximum(target, 1e-300))) - target).sum())
