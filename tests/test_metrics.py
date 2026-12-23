"""The risk and performance metrics against values worked out by hand."""

import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

from portfolio import (
    annualized_return, annualized_volatility, daily_returns, historical_cvar,
    historical_var, max_drawdown, parametric_var, portfolio_returns,
    sharpe_ratio, summary_table,
)


def test_daily_returns_are_simple_returns():
    prices = pd.DataFrame({"X": [100.0, 110.0, 99.0], "Y": [50.0, 50.0, 55.0]})
    returns = daily_returns(prices)
    assert returns.shape == (2, 2)
    assert returns["X"].tolist() == pytest.approx([0.10, -0.10])
    assert returns["Y"].tolist() == pytest.approx([0.0, 0.10])


def test_annualized_return_compounds():
    # One year of the same daily return compounds to (1 + g)^252 - 1.
    year = pd.Series([0.001] * 252)
    assert annualized_return(year) == pytest.approx(1.001**252 - 1)
    # Doubling over two years is sqrt(2) - 1 a year, whatever the path.
    two_years = pd.Series([1.0] + [0.0] * 503)
    assert annualized_return(two_years) == pytest.approx(2**0.5 - 1)
    # Half a year of 5% in total is 1.05^2 - 1 a year.
    half = pd.Series([0.05] + [0.0] * 125)
    assert annualized_return(half) == pytest.approx(1.05**2 - 1)


def test_annualized_return_of_nothing_is_an_error():
    with pytest.raises(ValueError, match="at least one daily return"):
        annualized_return(pd.Series([], dtype=float))


def test_annualized_return_of_a_table_is_per_column():
    returns = pd.DataFrame({"X": [0.001] * 252, "Y": [0.0] * 252})
    result = annualized_return(returns)
    assert result["X"] == pytest.approx(1.001**252 - 1)
    assert result["Y"] == pytest.approx(0.0)


def test_annualized_volatility_is_the_sample_deviation_times_root_252():
    returns = pd.Series([0.01, -0.01] * 50)
    sample_deviation = 0.01 * (100 / 99) ** 0.5
    assert annualized_volatility(returns) == pytest.approx(sample_deviation * 252**0.5)


def test_sharpe_ratio_is_excess_return_over_volatility():
    returns = pd.Series([0.012, -0.008] * 126)
    expected = (annualized_return(returns) - 0.02) / annualized_volatility(returns)
    assert sharpe_ratio(returns, risk_free=0.02) == pytest.approx(expected)
    assert sharpe_ratio(returns) == pytest.approx(annualized_return(returns) / annualized_volatility(returns))


def test_max_drawdown_is_the_worst_fall_from_a_peak():
    prices = pd.Series([100.0, 120.0, 90.0, 130.0, 117.0])
    assert max_drawdown(prices) == pytest.approx(90 / 120 - 1)
    assert max_drawdown(pd.Series([1.0, 2.0, 3.0])) == 0.0


def test_max_drawdown_needs_the_starting_value():
    # A value series built from returns starts after the first day. Without
    # the starting value in front, a loss on that day is not a drawdown.
    returns = pd.Series([-0.10, 0.05, 0.02])
    value = (1 + returns).cumprod()
    assert max_drawdown(value) == 0.0
    with_start = pd.concat([pd.Series([1.0]), value], ignore_index=True)
    assert max_drawdown(with_start) == pytest.approx(-0.10)


def test_historical_var_and_cvar_on_a_known_sample():
    # A hundred returns from -5.0% to +4.9% in steps of 0.1%. The 5th
    # percentile, interpolated as numpy does, lies between the fifth and the
    # sixth worst: -4.505%. Five returns are at or below it.
    returns = pd.Series(np.arange(-50, 50) / 1000)
    assert historical_var(returns) == pytest.approx(0.04505)
    assert historical_cvar(returns) == pytest.approx(0.048)
    assert historical_var(returns, confidence=0.99) == pytest.approx(0.04901)
    assert historical_cvar(returns, confidence=0.99) == pytest.approx(0.050)


def test_parametric_var_is_the_normal_quantile():
    returns = pd.Series([0.02, -0.01, 0.005, -0.015, 0.01, 0.0])
    mu, sigma = returns.mean(), returns.std()
    assert parametric_var(returns) == pytest.approx(-(mu - 1.6448536269514722 * sigma))
    assert parametric_var(returns, confidence=0.99) == pytest.approx(-(mu + norm.ppf(0.01) * sigma))


def test_parametric_var_is_close_to_historical_for_normal_returns():
    returns = pd.Series(np.random.default_rng(1).normal(0.0005, 0.01, 50_000))
    assert parametric_var(returns) == pytest.approx(historical_var(returns), rel=0.03)


def test_cvar_is_never_below_var(sample_returns):
    for column in sample_returns:
        series = sample_returns[column]
        assert historical_cvar(series) >= historical_var(series)
        assert historical_cvar(series, 0.99) >= historical_var(series, 0.99)


def test_portfolio_returns_are_the_weighted_sum():
    returns = pd.DataFrame({"X": [0.10, -0.10], "Y": [0.00, 0.10]})
    combined = portfolio_returns(returns, np.array([0.25, 0.75]))
    assert combined.tolist() == pytest.approx([0.025, 0.05])


def test_summary_table_holds_the_metrics_of_each_asset(sample_returns):
    table = summary_table(sample_returns, risk_free=0.02)
    assert list(table.index) == list(sample_returns.columns)
    assert list(table.columns) == ["Ann. return", "Ann. volatility", "Sharpe", "VaR 95% (1d)", "CVaR 95% (1d)"]
    for asset in sample_returns:
        series = sample_returns[asset]
        row = table.loc[asset]
        assert row["Ann. return"] == pytest.approx(annualized_return(series))
        assert row["Ann. volatility"] == pytest.approx(annualized_volatility(series))
        assert row["Sharpe"] == pytest.approx(sharpe_ratio(series, 0.02))
        assert row["VaR 95% (1d)"] == pytest.approx(historical_var(series))
        assert row["CVaR 95% (1d)"] == pytest.approx(historical_cvar(series))


def test_the_two_annual_returns_of_the_sample_data(sample_returns):
    # The summary table compounds (geometric); the optimizer uses the mean
    # daily return times 252 (arithmetic). The README gives both for TECH_A.
    tech = sample_returns["TECH_A"]
    assert annualized_return(tech) == pytest.approx(0.3892, abs=5e-5)
    assert tech.mean() * 252 == pytest.approx(0.3743, abs=5e-5)
