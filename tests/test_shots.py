"""Finite sampling of the readout: the sampler, its mean and its covariance."""
import itertools

import numpy as np
import pytest

from vqaudit.noise import contracted_closed_form
from vqaudit.shots import bit_probabilities, readout_covariance, sample_readout


def _statevector_probabilities(theta):
    """Output distribution of the circuit, computed gate by gate.

    Independent of the sampler: RY on each qubit of |0...0>, then the chain
    CNOT(0,1), CNOT(1,2), ... applied to the amplitudes.
    """
    n = len(theta)
    state = np.array([1.0])
    for t in theta:
        state = np.kron(state, np.array([np.cos(t / 2), np.sin(t / 2)]))
    for control in range(n - 1):
        new = np.zeros_like(state)
        for index in range(2 ** n):
            bits = [(index >> (n - 1 - q)) & 1 for q in range(n)]
            if bits[control]:
                bits[control + 1] ^= 1
            new[sum(b << (n - 1 - q) for q, b in enumerate(bits))] += state[index]
        state = new
    return state ** 2


def _parity_probabilities(theta, p=0.0):
    """Output distribution implied by the sampler's construction."""
    n = len(theta)
    q = bit_probabilities(theta, p)
    out = np.zeros(2 ** n)
    for x in itertools.product([0, 1], repeat=n):
        prob = np.prod([q[i] if x[i] else 1 - q[i] for i in range(n)])
        bits = np.cumsum(x) % 2
        out[sum(int(b) << (n - 1 - k) for k, b in enumerate(bits))] += prob
    return out


@pytest.mark.parametrize("n", [2, 3, 4])
def test_the_parity_construction_is_the_output_distribution_of_the_circuit(n):
    theta = np.random.default_rng(n).uniform(0, np.pi, n)
    np.testing.assert_allclose(_parity_probabilities(theta),
                               _statevector_probabilities(theta), atol=1e-12)


@pytest.mark.parametrize("p", [0.0, 0.05, 0.40])
def test_the_covariance_formula_is_exact_on_the_enumerated_distribution(p):
    """No sampling here: first and second moments from the full distribution."""
    n = 4
    theta = np.random.default_rng(7).uniform(0, np.pi, n)
    probs = _parity_probabilities(theta, p)
    z = np.array([[1 - 2 * ((index >> (n - 1 - k)) & 1) for k in range(n)]
                  for index in range(2 ** n)], dtype=float)
    mean = probs @ z
    second = (z * probs[:, None]).T @ z
    np.testing.assert_allclose(mean, contracted_closed_form(theta, p), atol=1e-12)
    np.testing.assert_allclose(second - np.outer(mean, mean),
                               readout_covariance(theta, 1, p), atol=1e-12)


def test_the_sampler_has_the_mean_and_covariance_of_the_formula():
    theta = np.random.default_rng(3).uniform(0, np.pi, 6)
    shots, p = 400, 0.05
    rng = np.random.default_rng(0)
    draws = np.array([sample_readout(theta, shots, rng, p) for _ in range(20_000)])
    cov = readout_covariance(theta, shots, p)
    standard_error = np.sqrt(np.diag(cov) / len(draws))
    assert np.all(np.abs(draws.mean(axis=0) - contracted_closed_form(theta, p))
                  < 5 * standard_error)
    # The standard error of a sample covariance is at most var * sqrt(2 / N).
    tolerance = 6 * np.diag(cov).max() * np.sqrt(2 / len(draws))
    np.testing.assert_allclose(np.cov(draws.T), cov, atol=tolerance)


def test_the_diagonal_is_the_binomial_variance():
    theta = np.array([0.3, 1.1, 2.0])
    z = contracted_closed_form(theta, 0.0)
    np.testing.assert_allclose(np.diag(readout_covariance(theta, 100)), (1 - z ** 2) / 100)


def test_the_estimate_tends_to_the_closed_form_with_more_shots():
    theta = np.random.default_rng(5).uniform(0, np.pi, 9)
    exact = contracted_closed_form(theta, 0.0)
    rng = np.random.default_rng(1)
    errors = [np.abs(sample_readout(theta, s, rng) - exact).max() for s in (100, 1_000_000)]
    assert errors[1] < errors[0]
    assert errors[1] < 5e-3
