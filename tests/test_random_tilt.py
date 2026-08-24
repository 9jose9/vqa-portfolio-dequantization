"""El control de ruido. Si no esta bien calibrado, no controla nada."""
import numpy as np
import pytest

from vqaudit.random_tilt import (calibrate_strength, frozen_tilt_strategy,
                                 random_tilt_strategy, tilted_portfolio)
from vqaudit.weights import distance_to_equal_weight


def _window(n_assets=15, rows=400, seed=0):
    import pandas as pd
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2018-01-01", periods=rows)
    steps = rng.normal(0.0003, 0.01, size=(rows, n_assets))
    return pd.DataFrame(100 * np.exp(np.cumsum(steps, axis=0)), index=idx)


def test_a_tilted_portfolio_is_on_the_simplex():
    rng = np.random.default_rng(0)
    for strength in (0.1, 1.0, 5.0):
        w = tilted_portfolio(12, strength, rng)
        assert w.sum() == pytest.approx(1.0)
        assert (w >= 0).all()


def test_zero_strength_is_exactly_equal_weight():
    w = tilted_portfolio(10, 0.0, np.random.default_rng(0))
    np.testing.assert_allclose(w, np.ones(10) / 10)


def test_distance_grows_with_strength():
    rng = np.random.default_rng(1)
    mean = lambda s: np.mean([distance_to_equal_weight(tilted_portfolio(12, s, rng))
                              for _ in range(400)])
    distances = [mean(s) for s in (0.2, 0.5, 1.0, 2.0)]
    assert all(np.diff(distances) > 0)


def test_calibration_hits_the_target_distance():
    """Lo que hace justo al control: el ruido se aparta de 1/N exactamente lo
    mismo que el VQA. Sin esto se estaria comparando magnitudes distintas."""
    n, target = 15, 0.3536
    strength = calibrate_strength(n, target, n_draws=4000)
    rng = np.random.default_rng(99)
    got = np.mean([distance_to_equal_weight(tilted_portfolio(n, strength, rng))
                   for _ in range(6000)])
    assert got == pytest.approx(target, abs=0.02)


def test_the_rotating_control_never_looks_at_the_data():
    """El control no puede tener informacion: si la tuviera dejaria de ser nulo.

    Dos ventanas radicalmente distintas deben producir la misma secuencia de
    carteras, porque lo unico que gobierna al control es su generador.
    """
    a = random_tilt_strategy(1.0, seed=7)
    b = random_tilt_strategy(1.0, seed=7)
    for shift in (0.0, 50.0):
        wa, _ = a(_window(seed=1) + shift)
        wb, _ = b(_window(seed=2) * (1.0 + shift))
        np.testing.assert_allclose(wa, wb)


def test_the_rotating_control_changes_every_rebalance():
    """Debe rotar, para que su turnover sea comparable al de una estrategia de
    verdad. Un control con turnover cero compararia dos cosas distintas."""
    strategy = random_tilt_strategy(1.0, seed=3)
    first, _ = strategy(_window())
    second, _ = strategy(_window())
    assert not np.allclose(first, second)


def test_the_frozen_control_does_not_rotate():
    strategy = frozen_tilt_strategy(1.0, seed=3)
    first, _ = strategy(_window())
    second, _ = strategy(_window(seed=5))
    np.testing.assert_allclose(first, second)


def test_the_two_controls_isolate_different_effects():
    """El que rota mezcla desviacion y rotacion; el fijo aisla la desviacion.
    Comparados entre si separan las dos explicaciones."""
    rotating = random_tilt_strategy(1.0, seed=11)
    frozen = frozen_tilt_strategy(1.0, seed=11)
    w_rot = [rotating(_window())[0] for _ in range(3)]
    w_fro = [frozen(_window())[0] for _ in range(3)]
    assert len({w.tobytes() for w in w_rot}) == 3
    assert len({w.tobytes() for w in w_fro}) == 1
