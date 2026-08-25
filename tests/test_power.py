"""El analisis de potencia. Se contrasta contra simulacion, no contra si mismo."""
import numpy as np
import pytest

from vqaudit.power import (minimum_detectable_sharpe, months_required,
                           power_at, summarise)
from vqaudit.sharpe_test import sharpe_difference_se, sharpe_difference_test


def _pair(T=252, edge=0.0, seed=0):
    """Dos estrategias con ruido comun y ruido propio.

    El ruido propio es imprescindible: sin el las dos series serian identicas
    cuando `edge` es cero, el error tipico saldria exactamente cero y todo el
    analisis degeneraria. Es el mismo caso limite que ya obligo a tratar
    `sharpe_difference_test` de forma explicita.
    """
    rng = np.random.default_rng(seed)
    common = rng.normal(0.006, 0.035, size=T)
    return (common + edge + rng.normal(0, 0.012, size=T),
            common + rng.normal(0, 0.012, size=T))


def test_a_higher_threshold_needs_a_bigger_effect():
    a, b = _pair()
    nominal = minimum_detectable_sharpe(a, b, threshold=1.645)
    deflated = minimum_detectable_sharpe(a, b, threshold=3.310)
    assert deflated > nominal


def test_more_months_shrink_the_detectable_effect():
    short = minimum_detectable_sharpe(*_pair(T=120), threshold=1.645)
    long = minimum_detectable_sharpe(*_pair(T=1200), threshold=1.645)
    assert long < short


def test_power_is_the_level_when_the_effect_is_zero():
    """Con efecto nulo, la probabilidad de superar el umbral es exactamente el
    nivel del contraste. Si no lo fuera, la formula estaria mal."""
    assert power_at(0.0, se=0.1, threshold=1.645) == pytest.approx(0.05, abs=1e-3)
    assert power_at(0.0, se=0.1, threshold=3.310) == pytest.approx(
        0.000466, abs=1e-4)


def test_power_grows_with_the_effect():
    values = [power_at(e, se=0.1, threshold=1.645) for e in (0.0, 0.1, 0.3, 0.6)]
    assert all(np.diff(values) > 0)
    assert values[-1] > 0.99


def test_the_minimum_detectable_effect_has_the_declared_power():
    """Comprobacion cruzada: si se inyecta exactamente el MDE, la potencia debe
    ser la pedida."""
    a, b = _pair()
    se = sharpe_difference_se(a, b)
    mde = minimum_detectable_sharpe(a, b, threshold=1.645, power=0.80)
    assert power_at(mde, se, 1.645) == pytest.approx(0.80, abs=1e-6)


@pytest.mark.slow
def test_the_minimum_detectable_effect_is_recovered_by_simulation():
    """El contraste que hace creible el numero.

    Se inyecta un efecto del tamano del MDE en series simuladas y se comprueba
    que el contraste lo detecta cerca del 80% de las veces.
    """
    base_a, base_b = _pair(T=252)
    se = sharpe_difference_se(base_a, base_b)
    mde = minimum_detectable_sharpe(base_a, base_b, threshold=1.645, power=0.80)
    # Un desplazamiento de la media que produzca esa diferencia de Sharpe.
    shift = mde * base_b.std(ddof=0)

    rng = np.random.default_rng(5)
    detections = 0
    trials = 150
    for _ in range(trials):
        common = rng.normal(0.006, 0.04, size=252)
        out = sharpe_difference_test(common + shift, common, n_boot=250,
                                     seed=int(rng.integers(1e6)))
        if out["estadistico"] > 1.645:
            detections += 1
    rate = detections / trials
    assert 0.65 < rate < 0.92, f"potencia empirica {rate:.3f}"


def test_months_required_scales_quadratically_with_the_inverse_effect():
    """El error tipico va como 1/sqrt(T), asi que halvar el efecto detectable
    cuadruplica los meses necesarios."""
    se, threshold = 0.2, 1.645
    big = months_required(0.4, se, 252, threshold)
    small = months_required(0.2, se, 252, threshold)
    assert small == pytest.approx(4 * big, rel=1e-9)


def test_summary_reports_both_thresholds():
    a, b = _pair(edge=0.0006)
    out = summarise(a, b, {"nominal": 1.645, "deflactado": 3.310})
    assert out["mde_deflactado"] > out["mde_nominal"]
    assert out["potencia_deflactado"] < out["potencia_nominal"]
    assert out["meses"] == 252
