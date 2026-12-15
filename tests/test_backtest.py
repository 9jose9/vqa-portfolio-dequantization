"""The backtest engine. It must reproduce the original protocol without surprises."""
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
    """Sanity check: a strategy that always returns the same thing does not trade,
    so costs cannot affect it."""
    prices = _prices()
    free = run_year(prices, 2018, _equal, cost_bps=0.0)
    costly = run_year(prices, 2018, _equal, cost_bps=100.0)
    assert free.mean_turnover == pytest.approx(0.0)
    np.testing.assert_allclose(free.monthly_returns, costly.monthly_returns)


def test_costs_reduce_returns_when_there_is_turnover():
    """The contrast that makes the turnover claim testable: if a strategy trades,
    costs must bite."""
    prices = _prices()
    rng = np.random.default_rng(1)
    def churn(w):
        return (rng.dirichlet(np.ones(w.shape[1])), False)

    free = run_year(prices, 2018, churn, cost_bps=0.0)
    rng = np.random.default_rng(1)
    costly = run_year(prices, 2018, churn, cost_bps=50.0)

    assert costly.mean_turnover > 0.5
    assert costly.total_return < free.total_return


def test_a_short_window_triggers_the_fallback():
    """With less than a year of history it cannot be trained, and the engine must
    say so instead of inventing a portfolio."""
    prices = _prices(start="2017-06-01", periods=400)
    r = run_year(prices, 2018, _equal, min_rows=252)
    assert r.fallbacks > 0


def test_returns_compound_geometrically_within_the_month():
    """The original compounds within the month. Summing daily returns would give
    another figure, and the differences from its tables would come from the engine."""
    prices = _prices()
    r = run_year(prices, 2018, _equal)
    daily = prices.pct_change()
    jan = daily.loc["2018-01-01":"2018-01-31"]
    expected = float((1 + (jan * (np.ones(4) / 4)).sum(axis=1)).prod() - 1)
    assert r.monthly_returns[0] == pytest.approx(expected)


def test_summary_aggregates_over_years():
    res = run_years(_prices(), [2016, 2017, 2018], _equal)
    s = summarise(res, "equal")
    assert s["years"] == 3
    assert s["fallbacks"] == 0
    assert 0.0 <= s["positive_years"] <= 1.0


# ------------------------------------------------------- data audit

def test_availability_reports_the_wire_order():
    """The wire order is the column order, and in the original that order is set by
    yfinance alphabetically. It must be recorded."""
    prices = _prices()
    prices.iloc[:500, 2] = np.nan
    av = availability(prices)
    assert list(av["wire_position"]) == [0, 1, 2, 3]
    assert av.loc[2, "first_quote"] > av.loc[0, "first_quote"]


def test_first_complete_year_accounts_for_late_assets():
    prices = _prices(start="2010-01-01")
    prices.loc[:"2013-06-01", "A2"] = np.nan
    assert first_complete_year(prices, window_years=5) == 2018


def test_window_shrinkage_detects_silent_sample_loss():
    """`pct_change().dropna()` drops the whole row if one asset is missing, so a
    nominal five-year window can shrink to half its size without anything
    flagging it."""
    prices = _prices(start="2010-01-01")
    prices.loc[:"2013-06-01", "A2"] = np.nan
    info = window_shrinkage(prices, 2016, window_years=5)
    assert info["fraction_kept"] < 0.75
    assert "A2" in info["incomplete_assets"]

    clean = window_shrinkage(prices, 2020, window_years=5)
    assert clean["fraction_kept"] > 0.99
    assert clean["incomplete_assets"] == []


def test_drift_makes_equal_weight_pay_turnover():
    """The equal-weight portfolio does NOT have zero turnover.

    Prices move within the month, so returning to 1/N on the rebalancing day
    requires trading. A recorded turnover of exactly 0.000 was an artefact of
    measuring against the target weight instead of the realised weight, and it
    made the benchmark cheaper in exactly the comparison on which the paper rests.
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
    without_drift = run_year(prices, 2021, fn, track_drift=False)
    with_drift = run_year(prices, 2021, fn, track_drift=True)

    assert without_drift.mean_turnover == 0.0
    assert with_drift.mean_turnover > 0.0


def test_drift_does_not_change_gross_returns():
    """Drift only changes what the turnover is measured against. Without costs, the
    returns must be identical; if they changed, it would be altering the portfolio."""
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


def test_carry_over_charges_the_january_rebalance():
    """Without carry-over every year starts from nothing and January is free.
    With it, January is charged against what December left, and nothing else
    changes: gross returns and the other eleven months are the same."""
    prices = _prices(periods=3200)

    def tilted(window):
        last = window.iloc[-1].to_numpy()
        return last / last.sum(), False

    plain = run_years(prices, [2019, 2020], tilted, cost_bps=10.0, track_drift=True)
    carried = run_years(prices, [2019, 2020], tilted, cost_bps=10.0, track_drift=True,
                        carry_over=True)

    assert plain[1].turnovers[0] == 0.0
    assert carried[1].turnovers[0] > 0.0
    assert carried[0].turnovers[0] == 0.0
    np.testing.assert_allclose(plain[1].turnovers[1:], carried[1].turnovers[1:], atol=1e-12)
    np.testing.assert_allclose(plain[0].monthly_returns, carried[0].monthly_returns, atol=1e-12)
    expected = plain[1].monthly_returns[0] - carried[1].turnovers[0] * 10.0 / 1e4
    assert carried[1].monthly_returns[0] == pytest.approx(expected, abs=1e-12)


def test_carry_over_is_off_by_default():
    prices = _prices(periods=3200)
    a = run_years(prices, [2019, 2020], _equal, cost_bps=10.0, track_drift=True)
    b = run_years(prices, [2019, 2020], _equal, cost_bps=10.0, track_drift=True,
                  carry_over=False)
    for x, y in zip(a, b):
        np.testing.assert_array_equal(x.monthly_returns, y.monthly_returns)


def test_buy_and_hold_return_is_the_weighted_growth_of_the_month():
    """With buy and hold the monthly return is the growth of each asset over the
    month weighted by the target, and nothing else in the engine changes."""
    prices = _prices(periods=3200)
    plain = run_year(prices, 2020, _equal)
    held = run_year(prices, 2020, _equal, buy_and_hold=True)

    month = prices.loc["2020-03-01":"2020-03-31"]
    before = prices.loc[:"2020-02-29"].iloc[-1]
    expected = float((month.iloc[-1] / before).mean() - 1.0)
    assert held.monthly_returns[2] == pytest.approx(expected, abs=1e-12)

    np.testing.assert_array_equal(plain.turnovers, held.turnovers)
    assert not np.allclose(plain.monthly_returns, held.monthly_returns, atol=1e-10)
    assert np.abs(plain.monthly_returns - held.monthly_returns).max() < 5e-3


def test_execution_lag_shifts_the_holding_period_by_one_trading_day():
    """Bought at the close of the first trading day, held until that of the next month."""
    prices = _prices()
    r = run_year(prices, 2018, _equal, execution_lag=1)
    daily = prices.pct_change()
    first_january = daily.loc["2018-01"].index[0]
    first_february = daily.loc["2018-02"].index[0]
    held = daily.loc[(daily.index > first_january) & (daily.index <= first_february)]
    expected = float((1 + (held * 0.25).sum(axis=1)).prod() - 1)
    assert r.monthly_returns[0] == pytest.approx(expected)


def test_execution_lag_neither_loses_nor_repeats_a_day():
    """Over the years the delayed months cover every day once, except the first."""
    prices = _prices()
    plain = np.concatenate([r.monthly_returns for r in run_years(prices, [2016, 2017], _equal)])
    lagged = np.concatenate([r.monthly_returns for r in
                             run_years(prices, [2016, 2017], _equal, execution_lag=1)])
    daily = prices.pct_change().mean(axis=1)
    assert len(plain) == len(lagged) == 24
    first_day = 1 + daily.loc["2016"].iloc[0]
    day_after_the_end = 1 + daily.loc["2018"].iloc[0]
    assert np.prod(1 + lagged) == pytest.approx(
        np.prod(1 + plain) / first_day * day_after_the_end)


def test_execution_lag_stops_at_the_last_price():
    prices = _prices().loc[:"2018-12-31"]
    r = run_year(prices, 2018, _equal, execution_lag=1)
    december = prices.pct_change().loc["2018-12"].iloc[1:]
    assert r.monthly_returns[-1] == pytest.approx(
        float((1 + (december * 0.25).sum(axis=1)).prod() - 1))


def test_execution_lag_does_not_change_the_weights():
    prices = _prices()

    def last_prices(window):
        w = window.iloc[-1].to_numpy()
        return w / w.sum(), False

    plain = run_year(prices, 2018, last_prices)
    lagged = run_year(prices, 2018, last_prices, execution_lag=1)
    for month, w in plain.weights.items():
        np.testing.assert_array_equal(w, lagged.weights[month])


@pytest.mark.parametrize("options", [
    {}, {"cost_bps": 10.0, "track_drift": True}, {"buy_and_hold": True}])
def test_without_lag_the_holding_period_is_the_calendar_month(options):
    """The inherited behaviour, month by month, against an independent selection."""
    prices = _prices()
    r = run_year(prices, 2018, _equal, **options)
    daily = prices.pct_change()
    held = np.full(4, 0.25)
    for i, got in enumerate(r.monthly_returns):
        block = daily.loc[f"2018-{i + 1:02d}"]
        growth = (1 + block).prod().to_numpy()
        gross = growth.mean() - 1 if options.get("buy_and_hold") else \
            (1 + block.mean(axis=1)).prod() - 1
        cost = np.abs(0.25 - held).sum() * options.get("cost_bps", 0.0) / 1e4
        assert got == pytest.approx(gross - cost)
        if options.get("track_drift"):
            held = growth / growth.sum()
