"""El efecto del ruido, contrastado contra el simulador de matriz densidad."""
import numpy as np
import pytest

from vqaudit.ansatz import paper_closed_form
from vqaudit.noise import (contracted_closed_form, depolarising_contraction,
                           noisy_readout)
from vqaudit.weights import equal_weight_fraction, expvals_to_weights


def test_zero_noise_leaves_the_expectation_untouched():
    assert depolarising_contraction(0.0) == 1.0
    theta = np.random.default_rng(0).normal(size=6)
    np.testing.assert_allclose(contracted_closed_form(theta, 0.0),
                               paper_closed_form(theta), atol=1e-14)


def test_maximal_noise_destroys_the_expectation():
    """Con p = 3/4 el canal despolarizante es completamente destructivo."""
    assert depolarising_contraction(0.75) == pytest.approx(0.0, abs=1e-12)


def test_the_contraction_is_multiplicative_in_the_number_of_channels():
    assert depolarising_contraction(0.05, 3) == pytest.approx(
        depolarising_contraction(0.05) ** 3)


@pytest.mark.parametrize("p", [0.0, 0.02, 0.1])
def test_the_closed_form_matches_the_density_matrix_simulator(p):
    """La prediccion analitica contra el simulador de verdad. Si no coincide,
    la explicacion del efecto del ruido esta mal."""
    n = 5
    readout = noisy_readout(n, 1, p, "chain")
    for seed in range(3):
        theta = np.random.default_rng(seed).normal(size=n)
        np.testing.assert_allclose(readout(theta),
                                   contracted_closed_form(theta, p), atol=1e-10)


def test_noise_pushes_the_portfolio_towards_equal_weight():
    """La afirmacion principal del modulo: el ruido no lleva al azar, lleva a 1/N.

    Los MISMOS sorteos de theta para todos los niveles de ruido. Con sorteos
    distintos por nivel, el ruido de Monte Carlo rompe la monotonia en los
    tramos donde el efecto es pequeno, y lo que se mediria seria el muestreo y
    no el ruido del circuito.
    """
    rng = np.random.default_rng(3)
    draws = rng.normal(size=(400, 12))

    levels = (0.0, 0.01, 0.05, 0.15, 0.4, 0.7)
    fractions = []
    for p in levels:
        values = [
            equal_weight_fraction(expvals_to_weights(contracted_closed_form(theta, p)))
            for theta in draws
        ]
        fractions.append(float(np.mean(values)))

    assert np.all(np.diff(fractions) > 0), f"deberia crecer: {fractions}"
    # Se contrasta la CONVERGENCIA, no un nivel inventado: la distancia que
    # queda hasta 1/N debe reducirse a una fraccion pequena de la inicial.
    remaining = [1.0 - f for f in fractions]
    assert remaining[-1] < 0.15 * remaining[0], (
        f"queda {remaining[-1]:.4f} de {remaining[0]:.4f}")


def test_the_contraction_grows_along_the_chain():
    """Los activos del final recogen mas factores de ruido, de modo que el ruido
    acentua el sesgo que ya tenia el mapa en lugar de repartirlo."""
    theta = np.zeros(8)          # cosenos a uno: aisla el efecto del ruido
    values = np.abs(contracted_closed_form(theta, 0.05))
    assert np.all(np.diff(values) < 0)


def test_a_noiseless_and_a_noisy_portfolio_differ():
    """Control: si el ruido no cambiara nada, no habria nada que reportar."""
    theta = np.random.default_rng(7).normal(size=10)
    clean = expvals_to_weights(contracted_closed_form(theta, 0.0))
    noisy = expvals_to_weights(contracted_closed_form(theta, 0.05))
    assert np.abs(clean - noisy).sum() > 0.05
