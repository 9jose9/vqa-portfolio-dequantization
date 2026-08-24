"""El mapa de lectura, y las dos propiedades que el articulo no enuncia."""
import numpy as np
import pytest

from vqaudit.ansatz import paper_closed_form
from vqaudit.weights import (
    distance_to_equal_weight,
    equal_weight_fraction,
    expvals_to_weights,
    max_distance_to_equal_weight,
    softmax_weights,
)


def test_weights_live_on_the_simplex():
    rng = np.random.default_rng(0)
    for _ in range(50):
        w = expvals_to_weights(rng.uniform(-1, 1, size=9))
        assert w.sum() == pytest.approx(1.0)
        assert (w >= 0).all()


def test_zero_expectations_give_the_equal_weight_portfolio():
    """El limite que explica la diversificacion observada: cuando <Z> -> 0, el
    mapa devuelve 1/n exactamente, sin que el optimizador haya hecho nada."""
    w = expvals_to_weights(np.zeros(12))
    np.testing.assert_allclose(w, np.ones(12) / 12)


def test_a_degenerate_readout_falls_back_to_equal_weight():
    """Con <Z_i> = 1 en todos los cables el mapa da 0/0. El original resuelve
    ese caso devolviendo pesos iguales, y aqui se replica."""
    np.testing.assert_allclose(expvals_to_weights(np.ones(6)), np.ones(6) / 6)
    np.testing.assert_allclose(expvals_to_weights(np.full(6, np.nan)), np.ones(6) / 6)


def test_distance_to_equal_weight_is_zero_at_equal_weight():
    assert distance_to_equal_weight(np.ones(10) / 10) == pytest.approx(0.0)
    assert equal_weight_fraction(np.ones(10) / 10) == pytest.approx(1.0)


def test_full_concentration_attains_the_maximum_distance():
    w = np.zeros(10)
    w[3] = 1.0
    assert distance_to_equal_weight(w) == pytest.approx(max_distance_to_equal_weight(10))
    assert equal_weight_fraction(w) == pytest.approx(0.0, abs=1e-12)


def test_the_paper_ansatz_lands_near_equal_weight():
    """La consecuencia cuantitativa que decide la interpretacion del articulo.

    Con inicializacion N(0,1), como en el original, la cartera resultante
    recorre la mayor parte del camino hacia 1/n antes de optimizar nada.
    """
    rng = np.random.default_rng(4)
    fractions = [
        equal_weight_fraction(expvals_to_weights(paper_closed_form(rng.normal(size=15))))
        for _ in range(500)
    ]
    assert np.mean(fractions) > 0.75


def test_softmax_covers_the_whole_simplex():
    """La referencia de expresividad: n parametros clasicos alcanzan cualquier
    cartera, incluidas las que el circuito no puede alcanzar."""
    target = np.array([0.7, 0.2, 0.05, 0.05])
    w = softmax_weights(np.log(target))
    np.testing.assert_allclose(w, target, atol=1e-12)
