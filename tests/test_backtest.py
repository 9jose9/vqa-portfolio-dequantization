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


def test_drift_makes_equal_weight_pay_turnover():
    """La cartera equiponderada NO tiene turnover cero.

    Los precios se mueven dentro del mes, de modo que volver a 1/N el dia del
    rebalanceo exige operar. Que el motor registrase 0,000 exacto era un
    artefacto de medir contra el peso objetivo en lugar de contra el realizado, y
    abarataba al benchmark justo en la comparacion que sostiene el trabajo.
    """
    import numpy as np
    import pandas as pd

    from vqaudit.backtest import run_year
    from vqaudit.strategies import baseline_strategy

    rng = np.random.default_rng(0)
    days = pd.date_range("2015-01-01", "2021-12-31", freq="B")
    prices = pd.DataFrame(
        100 * np.exp(np.cumsum(rng.normal(0.0003, 0.011, (len(days), 4)), axis=0)),
        index=days, columns=list("ABCD"))

    fn = baseline_strategy("equal_weight")
    sin_deriva = run_year(prices, 2021, fn, track_drift=False)
    con_deriva = run_year(prices, 2021, fn, track_drift=True)

    assert sin_deriva.mean_turnover == 0.0
    assert con_deriva.mean_turnover > 0.0


def test_drift_does_not_change_gross_returns():
    """La deriva solo cambia contra que se mide el turnover. Sin costes, los
    retornos deben ser identicos; si cambiaran, estaria alterando la cartera."""
    import numpy as np
    import pandas as pd

    from vqaudit.backtest import run_year
    from vqaudit.strategies import baseline_strategy

    rng = np.random.default_rng(1)
    days = pd.date_range("2015-01-01", "2021-12-31", freq="B")
    prices = pd.DataFrame(
        100 * np.exp(np.cumsum(rng.normal(0.0003, 0.011, (len(days), 4)), axis=0)),
        index=days, columns=list("ABCD"))

    fn = baseline_strategy("min_variance")
    a = run_year(prices, 2021, fn, track_drift=False, cost_bps=0.0)
    b = run_year(prices, 2021, fn, track_drift=True, cost_bps=0.0)
    np.testing.assert_allclose(a.monthly_returns, b.monthly_returns, atol=1e-12)
