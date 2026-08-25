"""La ley de escala. Se deriva, asi que se puede comprobar contra la derivacion."""
import numpy as np
import pytest

from vqaudit.fast import closed_form_batch
from vqaudit.scaling_law import (curve, expected_expval, measure,
                                 saturation_length)


def test_the_expected_cosine_matches_the_characteristic_function():
    """E[cos theta] = exp(-sigma^2/2) para theta normal centrada."""
    rng = np.random.default_rng(0)
    for sigma in (0.5, 1.0, 2.0):
        simulated = np.cos(rng.normal(scale=sigma, size=400_000)).mean()
        assert simulated == pytest.approx(np.exp(-sigma**2 / 2), abs=0.005)


@pytest.mark.parametrize("sigma", [0.5, 1.0, 1.5])
def test_the_expectation_decays_as_predicted(sigma):
    """E[<Z_k>] = exp(-k sigma^2 / 2), comprobado contra simulacion."""
    rng = np.random.default_rng(1)
    theta = rng.normal(scale=sigma, size=(200_000, 8))
    simulated = closed_form_batch(theta).mean(axis=0)
    predicted = [expected_expval(k, sigma) for k in range(1, 9)]
    np.testing.assert_allclose(simulated, predicted, atol=0.01)


def test_the_decay_is_geometric_not_polynomial():
    """La razon entre terminos consecutivos es constante. Si fuera polinomica el
    sesgo hacia 1/N crecería mucho mas despacio con n."""
    values = np.array([expected_expval(k, 1.0) for k in range(1, 10)])
    ratios = values[1:] / values[:-1]
    np.testing.assert_allclose(ratios, ratios[0], atol=1e-12)
    assert ratios[0] == pytest.approx(np.exp(-0.5))


def test_saturation_length_is_where_it_falls_to_one_over_e():
    for sigma in (0.5, 1.0, 2.0):
        k = saturation_length(sigma)
        assert expected_expval(k, sigma) == pytest.approx(1 / np.e)


def test_the_equal_weight_bias_grows_with_the_number_of_assets():
    """La prediccion principal: mas activos, mas parecida a 1/N."""
    fractions = [m["fraccion_media"] for m in curve(range(3, 31, 3), n_draws=3000)]
    assert np.all(np.diff(fractions) > 0), f"deberia crecer: {fractions}"
    assert fractions[-1] > fractions[0] + 0.2


def test_a_wider_initialisation_saturates_sooner():
    """sigma gobierna la escala. Con sigma grande el producto decae antes y la
    cartera se parece MAS a 1/N para el mismo n."""
    narrow = measure(12, sigma=0.5, n_draws=3000)["fraccion_media"]
    wide = measure(12, sigma=2.0, n_draws=3000)["fraccion_media"]
    assert wide > narrow


def test_the_measured_tail_matches_the_closed_form_prediction():
    """La simulacion y la derivacion deben coincidir, o una de las dos esta mal."""
    for n in (4, 8, 12):
        m = measure(n, sigma=1.0, n_draws=20_000)
        assert m["expval_ultimo_firmado"] == pytest.approx(
            m["expval_ultimo_teorico"], abs=0.02
        ), f"n={n}"
        # La media absoluta es mayor: el coseno cambia de signo.
        assert m["expval_ultimo_absoluto"] > m["expval_ultimo_teorico"]


def test_the_bias_is_smallest_at_the_small_end():
    """Control por el extremo pequeno: con pocos activos apenas hay saturacion,
    asi que la cartera se aparta mas de 1/N que con muchos.

    Se contrasta el orden y no un umbral fijo, porque el nivel absoluto depende
    de la normalizacion del mapa y un numero inventado no probaria nada.
    """
    small = measure(2, n_draws=6000)["fraccion_media"]
    large = measure(30, n_draws=6000)["fraccion_media"]
    assert small < large - 0.15, f"n=2 da {small:.3f}, n=30 da {large:.3f}"
