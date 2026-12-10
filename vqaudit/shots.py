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


def exact_readout_batch(thetas: np.ndarray, p: float = 0.0) -> np.ndarray:
    """Exact `<Z_k>` for each row of `thetas`: the cumulative product of the
    contracted cosines."""
    return np.cumprod(_contracted_cosines(np.atleast_2d(thetas), p), axis=1)


def sample_readout_batch(thetas: np.ndarray, shots: int, rng: np.random.Generator,
                         p: float = 0.0) -> np.ndarray:
    """Estimates of `<Z_k>` from `shots` measurements, for each row of `thetas`.

    The estimate depends on the shots only through the number `N_k` of shots in
    which the measured bit of qubit `k` is 1. That count is a Markov chain over
    the qubits: of the `N_{k-1}` shots whose parity was 1, those in which qubit
    `k` reads 0 keep it, and of the others, those in which it reads 1 acquire
    it. The estimates have exactly the joint distribution of `sample_readout`
    and the cost does not depend on `shots`.
    """
    q = bit_probabilities(np.atleast_2d(thetas), p)
    ones = rng.binomial(shots, q[:, 0])
    counts = np.empty(q.shape)
    counts[:, 0] = ones
    for k in range(1, q.shape[1]):
        ones = rng.binomial(ones, 1.0 - q[:, k]) + rng.binomial(shots - ones, q[:, k])
        counts[:, k] = ones
    return 1.0 - 2.0 * counts / shots


def shift_gradient(theta: np.ndarray, cost_of_readout, estimate, h: float = 1e-6) -> np.ndarray:
    """Gradient of `cost_of_readout(z(theta))` from `2n + 1` readout estimates.

    `estimate` maps a batch of angle vectors to a batch of readouts, sampled or
    exact. The derivative of the readout is taken with the parameter-shift rule,
    exact for `R_Y` rotations with or without the depolarising channel; the
    derivative of the classical cost is a central difference at the estimate of
    `z(theta)`.
    """
    theta = np.asarray(theta, dtype=float)
    n = len(theta)
    shift = (np.pi / 2.0) * np.eye(n)
    z = estimate(np.vstack([theta, theta + shift, theta - shift]))
    dz = (z[1:n + 1] - z[n + 1:]) / 2.0
    dcost = np.empty(n)
    for k in range(n):
        step = np.zeros(n)
        step[k] = h
        dcost[k] = (cost_of_readout(z[0] + step) - cost_of_readout(z[0] - step)) / (2.0 * h)
    return dz @ dcost


def optimise_with_shift_rule(estimate, n_params: int, mu: np.ndarray, cov: np.ndarray,
                             budget: int = 100, stepsize: float = 0.01, seed: int = 42,
                             beta1: float = 0.9, beta2: float = 0.999,
                             eps: float = 1e-8) -> np.ndarray:
    """Adam as in `vqaudit.optimise.optimise`, with the gradient of
    `shift_gradient`. Returns the trained angles."""
    from vqaudit.optimise import negative_sharpe
    from vqaudit.weights import expvals_to_weights

    def cost(z):
        return negative_sharpe(expvals_to_weights(z), mu, cov)

    theta = np.random.RandomState(seed).randn(n_params)
    m = np.zeros(n_params)
    v = np.zeros(n_params)
    for step in range(1, budget + 1):
        grad = shift_gradient(theta, cost, estimate)
        m = beta1 * m + (1 - beta1) * grad
        v = beta2 * v + (1 - beta2) * grad * grad
        theta = theta - stepsize * (m / (1 - beta1**step)) / (
            np.sqrt(v / (1 - beta2**step)) + eps
        )
    return theta
