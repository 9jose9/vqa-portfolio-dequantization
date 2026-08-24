"""El resultado analitico del trabajo, comprobado contra el simulador.

Si estos tests pasan, la afirmacion central no depende de ningun dato de
mercado ni de ninguna eleccion de diseno: es una identidad algebraica.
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


# ------------------------------------------------------- la identidad central

@pytest.mark.parametrize("n", [2, 3, 5, 8, 10])
def test_the_circuit_is_a_cumulative_product_of_cosines(n):
    """<Z_k> = prod_{i<=k} cos(theta_i).

    Es el resultado que reduce el circuito auditado a tres operaciones de
    numpy. Se comprueba contra el simulador de estados, no contra otra formula.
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
    """El cable 0 solo actua como control, y un CNOT no altera el Z del control.

    Es el primer eslabon de la propagacion, y explica por que el primer activo
    del alfabeto recibe un tratamiento distinto a todos los demas.
    """
    for seed in range(5):
        theta = _theta(6, seed)
        assert paper_circuit_expvals(theta)[0] == pytest.approx(np.cos(theta[0]), abs=1e-12)


def test_without_the_chain_the_qubits_are_independent():
    """Control: sin CNOTs, <Z_i> = cos(theta_i) sin producto acumulado.

    Aisla que la cadena es lo unico que acopla los cables, y que ese
    acoplamiento es multiplicativo, no cuantico en ningun sentido util.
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


# --------------------------------------------- consecuencias estructurales

def test_the_expectations_decay_along_the_chain():
    """El producto de cosenos decae, asi que <Z_k> -> 0 al avanzar en la cadena.

    Es la razon mecanica de que los activos del final reciban pesos
    practicamente identicos: no es una propiedad de esos activos.
    """
    rng = np.random.default_rng(5)
    magnitudes = np.abs([paper_closed_form(rng.normal(size=12)) for _ in range(400)]).mean(axis=0)
    assert magnitudes[0] > 0.5
    assert magnitudes[-1] < 0.05
    assert np.all(np.diff(magnitudes) <= 1e-12), "el decaimiento debe ser monotono"


def test_the_ansatz_is_not_invariant_to_asset_ordering():
    """Permutar los activos cambia la cartera.

    Un optimizador de carteras cuyo resultado dependa de en que orden se
    escriban los tickers no esta optimizando la cartera. La cadena de CNOTs no
    es simetrica bajo permutacion de cables, asi que esto es inevitable.
    """
    theta = _theta(8, seed=2)
    direct = paper_closed_form(theta)
    reversed_ = paper_closed_form(theta[::-1])
    assert not np.allclose(np.sort(direct), np.sort(reversed_), atol=1e-6)


@pytest.mark.parametrize("entangler", sorted(ENTANGLERS))
def test_every_ansatz_returns_one_expectation_per_qubit(entangler):
    """La afirmacion general: sea cual sea el ansatz, la salida son n numeros.

    De ahi que no pueda haber ventaja de expresividad: n numeros en [-1,1]
    llevados al simplex es exactamente lo que una parametrizacion clasica con
    n grados de libertad ya cubre.
    """
    n, layers = 5, 2
    out = layered_expvals(_theta(n * layers, seed=1), n, layers, entangler)
    assert out.shape == (n,)
    assert np.all(np.abs(out) <= 1.0 + 1e-12)
