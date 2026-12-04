"""The analytical result of this work, checked against the simulator.

If these tests pass, the central claim does not depend on any market data or
on any design choice: it is an algebraic identity.
"""
import numpy as np
import pytest

from vqaudit.ansatz import (
    ENTANGLERS,
    classical_cosine,
    layered_expvals,
    paper_circuit_expvals,
    paper_closed_form,
)


def _theta(n, seed=0):
    return np.random.default_rng(seed).normal(size=n)


# ------------------------------------------------------- the central identity

@pytest.mark.parametrize("n", [2, 3, 5, 8, 10])
def test_the_circuit_is_a_cumulative_product_of_cosines(n):
    """<Z_k> = prod_{i<=k} cos(theta_i).

    It is the result that reduces the audited circuit to three numpy operations.
    It is checked against the state simulator, not against another formula.
    """
    for seed in range(5):
        theta = _theta(n, seed)
        np.testing.assert_allclose(
            paper_circuit_expvals(theta), paper_closed_form(theta), atol=1e-12
        )


@pytest.mark.slow
def test_the_identity_holds_at_the_size_used_in_the_paper():
    theta = _theta(15, seed=7)
    np.testing.assert_allclose(
        paper_circuit_expvals(theta), paper_closed_form(theta), atol=1e-12
    )


def test_the_first_qubit_never_feels_the_entangler():
    """Wire 0 only acts as a control, and a CNOT does not alter the control's Z.

    This is the first link in the propagation, and it explains why the first asset
    in the list is treated differently from all the others.
    """
    for seed in range(5):
        theta = _theta(6, seed)
        assert paper_circuit_expvals(theta)[0] == pytest.approx(np.cos(theta[0]), abs=1e-12)


def test_without_the_chain_the_qubits_are_independent():
    """Control: without CNOTs, <Z_i> = cos(theta_i) with no cumulative product.

    This isolates the fact that the chain is the only thing coupling the wires,
    and that the coupling is multiplicative, not quantum in any useful sense.
    """
    theta = _theta(6, seed=3)
    got = layered_expvals(theta, n_qubits=6, n_layers=1, entangler="none")
    np.testing.assert_allclose(got, classical_cosine(theta), atol=1e-12)


def test_one_layer_with_chain_recovers_the_paper_ansatz():
    theta = _theta(7, seed=11)
    np.testing.assert_allclose(
        layered_expvals(theta, n_qubits=7, n_layers=1, entangler="chain"),
        paper_closed_form(theta),
        atol=1e-12,
    )


# --------------------------------------------- structural consequences

def test_the_expectations_decay_along_the_chain():
    """The product of cosines decays, so <Z_k> -> 0 along the chain.

    This is the mechanical reason why the assets at the end receive practically
    identical weights: it is not a property of those assets.
    """
    rng = np.random.default_rng(5)
    magnitudes = np.abs([paper_closed_form(rng.normal(size=12)) for _ in range(400)]).mean(axis=0)
    assert magnitudes[0] > 0.5
    assert magnitudes[-1] < 0.05
    assert np.all(np.diff(magnitudes) <= 1e-12), "the decay must be monotonic"


def test_the_ansatz_is_not_invariant_to_asset_ordering():
    """Permuting the assets changes the portfolio.

    A portfolio optimiser whose result depends on the order in which the tickers
    are written is not optimising the portfolio. The CNOT chain is not symmetric
    under permutation of wires, so this is unavoidable.
    """
    theta = _theta(8, seed=2)
    direct = paper_closed_form(theta)
    reversed_ = paper_closed_form(theta[::-1])
    assert not np.allclose(np.sort(direct), np.sort(reversed_), atol=1e-6)


@pytest.mark.parametrize("entangler", sorted(ENTANGLERS))
def test_every_ansatz_returns_one_expectation_per_qubit(entangler):
    """The general claim: whatever the ansatz, the output is n numbers.

    Hence there can be no expressivity advantage: n numbers in [-1,1] mapped to
    the simplex is exactly what a classical parametrisation with n degrees of
    freedom already covers.
    """
    n, layers = 5, 2
    out = layered_expvals(_theta(n * layers, seed=1), n, layers, entangler)
    assert out.shape == (n,)
    assert np.all(np.abs(out) <= 1.0 + 1e-12)
