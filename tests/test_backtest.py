"""El motor del backtest. Debe reproducir el protocolo original sin sorpresas."""
import numpy as np
import pandas as pd
import pytest

from vqaudit.backtest import run_year, run_years, summarise
from vqaudit.data import availability, first_complete_year, window_shrinkage


def _prices(start="2010-01-01", periods=3000, n_assets=4, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range(start, periods=periods)
    steps = rng.normal(0.0003, 0.01, size=(periods, n_assets))
    return pd.DataFrame(100 * np.exp(np.cumsum(steps, axis=0)), index=idx,
                        columns=[f"A{i}" for i in range(n_assets)])


def _equal(window):
    n = window.shape[1]
    return np.ones(n) / n, False


def test_a_year_has_twelve_rebalances():
    r = run_year(_prices(), 2018, _equal)
    assert len(r.monthly_returns) == 12
    assert len(r.weights) == 12


def test_equal_weight_has_no_turnover():
    """Cordura: una estrategia que devuelve siempre lo mismo no rota nada, y por
    tanto los costes no pueden afectarla."""
    prices = _prices()
    free = run_year(prices, 2018, _equal, cost_bps=0.0)
    costly = run_year(prices, 2018, _equal, cost_bps=100.0)
    assert free.mean_turnover == pytest.approx(0.0)
    np.testing.assert_allclose(free.monthly_returns, costly.monthly_returns)


def test_costs_reduce_returns_when_there_is_turnover():
    """El contraste que hace evaluable la afirmacion sobre turnover: si una
    estrategia rota, los costes tienen que morderla."""
    prices = _prices()
    rng = np.random.default_rng(1)
    churn = lambda w: (rng.dirichlet(np.ones(w.shape[1])), False)

    free = run_year(prices, 2018, churn, cost_bps=0.0)
    rng = np.random.default_rng(1)
    costly = run_year(prices, 2018, churn, cost_bps=50.0)

    assert costly.mean_turnover > 0.5
    assert costly.total_return < free.total_return


def test_a_short_window_triggers_the_fallback():
    """Con menos de un ano de historia no se puede entrenar, y el motor debe
    decirlo en lugar de inventarse una cartera."""
    prices = _prices(start="2017-06-01", periods=400)
    r = run_year(prices, 2018, _equal, min_rows=252)
    assert r.fallbacks > 0


def test_returns_compound_geometrically_within_the_month():
    """El original compone dentro del mes. Sumar los retornos diarios daria
    otra cifra, y las diferencias con sus tablas vendrian del motor."""
    prices = _prices()
    r = run_year(prices, 2018, _equal)
    daily = prices.pct_change()
    jan = daily.loc["2018-01-01":"2018-01-31"]
    expected = float((1 + (jan * (np.ones(4) / 4)).sum(axis=1)).prod() - 1)
    assert r.monthly_returns[0] == pytest.approx(expected)


def test_summary_aggregates_over_years():
    res = run_years(_prices(), [2016, 2017, 2018], _equal)
    s = summarise(res, "equal")
    assert s["anos"] == 3
    assert s["fallbacks"] == 0
    assert 0.0 <= s["anos_positivos"] <= 1.0


# ------------------------------------------------------- auditoria de datos

def test_availability_reports_the_wire_order():
    """El orden de los cables es el orden de las columnas, y en el original ese
    orden lo fija yfinance alfabeticamente. Debe quedar registrado."""
    prices = _prices()
    prices.iloc[:500, 2] = np.nan
    av = availability(prices)
    assert list(av["posicion_cable"]) == [0, 1, 2, 3]
    assert av.loc[2, "primera_cotizacion"] > av.loc[0, "primera_cotizacion"]


def test_first_complete_year_accounts_for_late_assets():
    prices = _prices(start="2010-01-01")
    prices.loc[:"2013-06-01", "A2"] = np.nan
    assert first_complete_year(prices, window_years=5) == 2018


def test_window_shrinkage_detects_silent_sample_loss():
    """`pct_change().dropna()` elimina la fila entera si falta un activo, de
    modo que una ventana nominal de cinco anos puede quedarse en la mitad sin
    que nada lo senale."""
    prices = _prices(start="2010-01-01")
    prices.loc[:"2013-06-01", "A2"] = np.nan
    info = window_shrinkage(prices, 2016, window_years=5)
    assert info["fraccion_conservada"] < 0.75
    assert "A2" in info["activos_incompletos"]

    clean = window_shrinkage(prices, 2020, window_years=5)
    assert clean["fraccion_conservada"] > 0.99
    assert clean["activos_incompletos"] == []
