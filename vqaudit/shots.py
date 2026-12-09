"""Finite sampling of the one-layer readout, drawn exactly.

Before the CNOT chain the qubits are independent: qubit `i` reads 1 with
probability `(1 - cos(theta_i)) / 2`. The chain maps the measured bit of qubit
`k` to the parity of the first `k` of those bits. A shot is therefore `n`
independent Bernoulli draws followed by a cumulative XOR, and no simulator is
needed. All `n` observables are read from the same shots, so their estimates are
correlated, and the correlation has a closed form.

A single-qubit depolarising channel of strength `p` after each rotation
contracts `cos(theta_i)` by `lambda = 1 - 4p/3` and leaves the qubits
independent, so it only changes the Bernoulli probabilities.
"""
from __future__ import annotations

import numpy as np

from vqaudit.noise import depolarising_contraction


def _contracted_cosines(theta: np.ndarray, p: float) -> np.ndarray:
    return depolarising_contraction(p) * np.cos(np.asarray(theta, dtype=float))


def bit_probabilities(theta: np.ndarray, p: float = 0.0) -> np.ndarray:
    """Probability that each qubit reads 1 before the chain."""
    return (1.0 - _contracted_cosines(theta, p)) / 2.0


def sample_readout(theta: np.ndarray, shots: int, rng: np.random.Generator,
                   p: float = 0.0) -> np.ndarray:
    """Estimate of `<Z_k>` for every qubit from `shots` joint measurements."""
    q = bit_probabilities(theta, p)
    before_chain = rng.random((shots, len(q))) < q
    after_chain = np.cumsum(before_chain, axis=1) % 2
    return 1.0 - 2.0 * after_chain.mean(axis=0)


def readout_covariance(theta: np.ndarray, shots: int, p: float = 0.0) -> np.ndarray:
    """Covariance matrix of the estimate returned by `sample_readout`.

    Propagated backward through the chain, `Z_j Z_k` with `j <= k` becomes the
    product of `Z` on the qubits `j+1, ..., k`, because the factors on the first
    `j` qubits cancel. Hence `E[Z_j Z_k] = prod_{j<i<=k} c_i`, with `c_i` the
    contracted cosine, and

        Cov(z_j, z_k) = (prod_{j<i<=k} c_i - E[z_j] E[z_k]) / shots .

    On the diagonal this is the binomial variance `(1 - E[z_k]^2) / shots`.
    """
    c = _contracted_cosines(theta, p)
    n = len(c)
    z = np.cumprod(c)
    cov = np.empty((n, n))
    for j in range(n):
        between = np.concatenate([[1.0], np.cumprod(c[j + 1:])])
        cov[j, j:] = between - z[j] * z[j:]
        cov[j:, j] = cov[j, j:]
    return cov / shots
