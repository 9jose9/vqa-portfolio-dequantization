"""The fast version must give EXACTLY the same result as the slow one.

It is the only reason it can be used. A speed-up that changes the result is not
a speed-up but a different method, and a silent discrepancy would alter the
conclusions without anyone noticing.
"""
import numpy as np
import pytest

from vqaudit.ansatz import paper_closed_form
from vqaudit.fast import (closed_form_batch, negative_sharpe_batch,
                          optimise_fast, weights_batch)
from vqaudit.optimise import negative_sharpe, optimise
from vqaudit.weights import expvals_to_weights


def _problem(n_assets=9, seed=0):
    rng = np.random.default_rng(seed)
    factor = rng.normal(scale=0.01, size=(900, 1))
    rets = 0.5 * factor + rng.normal(scale=0.009, size=(900, n_assets))
    rets += np.linspace(-2e-4, 4e-4, n_assets)
    mu = rets.mean(axis=0) * 252
    cov = np.cov(rets, rowvar=False) * 252
    return mu, cov


@pytest.mark.parametrize("n", [3, 7, 12])
def test_batched_readout_matches_the_scalar_one(n):
    rng = np.random.default_rng(0)
    batch = rng.normal(size=(15, n))
    expected = np.array([paper_closed_form(row) for row in batch])
    np.testing.assert_allclose(closed_form_batch(batch), expected, atol=1e-14)


def test_batched_weights_match_the_scalar_ones():
    rng = np.random.default_rng(1)
    batch = rng.uniform(-1, 1, size=(20, 8))
    expected = np.array([expvals_to_weights(row) for row in batch])
    np.testing.assert_allclose(weights_batch(batch), expected, atol=1e-12)


def test_batched_weights_handle_the_degenerate_row():
    """A row with every <Z> equal to one gives 0/0 and must fall back to equal
    weights, as in the scalar version. If the batch did not replicate this, a
    degenerate rebalance would give different results depending on the path used."""
    batch = np.vstack([np.ones(6), np.zeros(6)])
    got = weights_batch(batch)
    np.testing.assert_allclose(got[0], np.ones(6) / 6)
    np.testing.assert_allclose(got[1], np.ones(6) / 6)


def test_batched_cost_matches_the_scalar_one():
    mu, cov = _problem()
    rng = np.random.default_rng(2)
    weights = rng.dirichlet(np.ones(len(mu)), size=12)
    expected = np.array([negative_sharpe(w, mu, cov) for w in weights])
    np.testing.assert_allclose(negative_sharpe_batch(weights, mu, cov), expected, atol=1e-12)


@pytest.mark.parametrize("budget", [0, 25, 100])
def test_the_fast_optimiser_reproduces_the_slow_one(budget):
    """The check that authorises its use: same trajectory, same optimum."""
    mu, cov = _problem()
    fast_w, fast_cost = optimise_fast(len(mu), mu, cov, budget=budget, seed=42)
    slow = optimise(paper_closed_form, len(mu), mu, cov, budget=budget, seed=42)
    np.testing.assert_allclose(fast_w, slow.weights, atol=1e-10)
    assert fast_cost == pytest.approx(slow.final_cost, abs=1e-10)


def test_the_fast_optimiser_is_faster():
    import time
    mu, cov = _problem(n_assets=15)
    t0 = time.perf_counter()
    optimise_fast(15, mu, cov, budget=200)
    fast = time.perf_counter() - t0
    t0 = time.perf_counter()
    optimise(paper_closed_form, 15, mu, cov, budget=200)
    slow = time.perf_counter() - t0
    assert fast < slow, f"fast {fast:.3f}s versus slow {slow:.3f}s"


def test_different_seeds_give_different_starting_points():
    mu, cov = _problem()
    a, _ = optimise_fast(len(mu), mu, cov, budget=0, seed=1)
    b, _ = optimise_fast(len(mu), mu, cov, budget=0, seed=2)
    assert not np.allclose(a, b)


# --------------------------------------------- batched simulated circuit

def test_the_broadcast_circuit_matches_the_closed_form():
    """A layer with a chain has a closed form, so the broadcast circuit must
    reproduce it. This is the check that authorises using broadcasting."""
    from vqaudit.fast import circuit_batch
    readout = circuit_batch(7, 1, "chain")
    batch = np.random.default_rng(0).normal(size=(6, 7))
    np.testing.assert_allclose(readout(batch), closed_form_batch(batch), atol=1e-12)


def test_the_broadcast_circuit_matches_one_at_a_time():
    """And for ansatzes without a closed form, against one-at-a-time evaluation."""
    from vqaudit.ansatz import layered_expvals
    from vqaudit.fast import circuit_batch

    n, layers = 6, 2
    readout = circuit_batch(n, layers, "ring")
    batch = np.random.default_rng(1).normal(size=(5, n * layers))
    expected = np.array([layered_expvals(row, n, layers, "ring") for row in batch])
    np.testing.assert_allclose(readout(batch), expected, atol=1e-12)


def test_optimising_through_the_circuit_matches_the_closed_form_route():
    """The optimiser must give the same result along both paths when they coincide."""
    from vqaudit.fast import circuit_batch
    mu, cov = _problem(n_assets=7)
    a, cost_a = optimise_fast(7, mu, cov, budget=40, seed=42)
    b, cost_b = optimise_fast(7, mu, cov, budget=40, seed=42,
                              readout=circuit_batch(7, 1, "chain"))
    np.testing.assert_allclose(a, b, atol=1e-9)
    assert cost_a == pytest.approx(cost_b, abs=1e-9)
