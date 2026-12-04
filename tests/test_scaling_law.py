"""The scaling law. It is derived, so it can be checked against the derivation."""
import numpy as np
import pytest

from vqaudit.fast import closed_form_batch
from vqaudit.scaling_law import (curve, expected_expval, measure,
                                 saturation_length)


def test_the_expected_cosine_matches_the_characteristic_function():
    """E[cos theta] = exp(-sigma^2/2) for a centred normal theta."""
    rng = np.random.default_rng(0)
    for sigma in (0.5, 1.0, 2.0):
        simulated = np.cos(rng.normal(scale=sigma, size=400_000)).mean()
        assert simulated == pytest.approx(np.exp(-sigma**2 / 2), abs=0.005)


@pytest.mark.parametrize("sigma", [0.5, 1.0, 1.5])
def test_the_expectation_decays_as_predicted(sigma):
    """E[<Z_k>] = exp(-k sigma^2 / 2), checked against simulation."""
    rng = np.random.default_rng(1)
    theta = rng.normal(scale=sigma, size=(200_000, 8))
    simulated = closed_form_batch(theta).mean(axis=0)
    predicted = [expected_expval(k, sigma) for k in range(1, 9)]
    np.testing.assert_allclose(simulated, predicted, atol=0.01)


def test_the_decay_is_geometric_not_polynomial():
    """The ratio between consecutive terms is constant. If it were polynomial, the
    bias towards 1/N would grow much more slowly with n."""
    values = np.array([expected_expval(k, 1.0) for k in range(1, 10)])
    ratios = values[1:] / values[:-1]
    np.testing.assert_allclose(ratios, ratios[0], atol=1e-12)
    assert ratios[0] == pytest.approx(np.exp(-0.5))


def test_saturation_length_is_where_it_falls_to_one_over_e():
    for sigma in (0.5, 1.0, 2.0):
        k = saturation_length(sigma)
        assert expected_expval(k, sigma) == pytest.approx(1 / np.e)


def test_the_equal_weight_bias_grows_with_the_number_of_assets():
    """The main prediction: more assets, closer to 1/N."""
    fractions = [m["fraccion_media"] for m in curve(range(3, 31, 3), n_draws=3000)]
    assert np.all(np.diff(fractions) > 0), f"should increase: {fractions}"
    assert fractions[-1] > fractions[0] + 0.2


def test_a_wider_initialisation_saturates_sooner():
    """sigma governs the scale. With large sigma the product decays sooner and the
    portfolio looks MORE like 1/N for the same n."""
    narrow = measure(12, sigma=0.5, n_draws=3000)["fraccion_media"]
    wide = measure(12, sigma=2.0, n_draws=3000)["fraccion_media"]
    assert wide > narrow


def test_the_measured_tail_matches_the_closed_form_prediction():
    """Simulation and derivation must agree, or one of them is wrong."""
    for n in (4, 8, 12):
        m = measure(n, sigma=1.0, n_draws=20_000)
        assert m["expval_ultimo_firmado"] == pytest.approx(
            m["expval_ultimo_teorico"], abs=0.02
        ), f"n={n}"
        # The absolute mean is larger: the cosine changes sign.
        assert m["expval_ultimo_absoluto"] > m["expval_ultimo_teorico"]


def test_the_bias_is_smallest_at_the_small_end():
    """Control at the small end: with few assets there is barely any saturation,
    so the portfolio departs more from 1/N than with many.

    The ordering is tested rather than a fixed threshold, because the absolute level
    depends on the map's normalisation, and an invented number would prove nothing.
    """
    small = measure(2, n_draws=6000)["fraccion_media"]
    large = measure(30, n_draws=6000)["fraccion_media"]
    assert small < large - 0.15, f"n=2 gives {small:.3f}, n=30 gives {large:.3f}"
