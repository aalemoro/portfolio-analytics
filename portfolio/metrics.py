"""
Performance and risk metrics.

All metrics work on daily price or return series and annualize with 252
trading days. Rates are decimals (0.02 = 2%).
"""

import numpy as np
import pandas as pd

TRADING_DAYS = 252


def daily_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """Simple daily returns from a price DataFrame."""
    return prices.pct_change().dropna()


def annualized_return(returns: pd.Series | pd.DataFrame) -> float | pd.Series:
    """Geometric annualized return from daily returns: what the series
    compounded to, scaled to 252 days. The optimizer works with the other
    convention, the mean daily return times 252 (see annualized_inputs)."""
    compounded = (1 + returns).prod()
    n_days = returns.shape[0]
    if n_days == 0:
        raise ValueError("annualized_return needs at least one daily return")
    return compounded ** (TRADING_DAYS / n_days) - 1


def annualized_volatility(returns: pd.Series | pd.DataFrame) -> float | pd.Series:
    """Annualized standard deviation of daily returns."""
    return returns.std() * np.sqrt(TRADING_DAYS)


def sharpe_ratio(returns: pd.Series | pd.DataFrame, risk_free: float = 0.0):
    """Annualized Sharpe ratio: excess return per unit of volatility."""
    ann_ret = annualized_return(returns)
    ann_vol = annualized_volatility(returns)
    return (ann_ret - risk_free) / ann_vol


def max_drawdown(prices: pd.Series) -> float:
    """Worst peak-to-trough decline of a price (or portfolio value) series.

    The series must include its starting value. A value series built from
    returns, such as (1 + returns).cumprod(), starts after the first day:
    put the initial value in front of it, or a loss on that day is missed.
    """
    running_max = prices.cummax()
    drawdown = prices / running_max - 1
    return drawdown.min()


def historical_var(returns: pd.Series, confidence: float = 0.95) -> float:
    """Historical Value at Risk (one-day, as a positive loss number).

    'With 95% confidence, the one-day loss will not exceed VaR.'
    """
    return -np.percentile(returns, (1 - confidence) * 100)


def historical_cvar(returns: pd.Series, confidence: float = 0.95) -> float:
    """Conditional VaR (expected shortfall): average loss beyond the VaR."""
    var = historical_var(returns, confidence)
    tail_losses = returns[returns <= -var]
    return -tail_losses.mean()


def parametric_var(returns: pd.Series, confidence: float = 0.95) -> float:
    """Gaussian (variance-covariance) one-day VaR.

    Assumes normally distributed returns — a strong assumption, which is
    precisely why the example reports it next to the historical VaR.
    """
    from scipy.stats import norm

    mu, sigma = returns.mean(), returns.std()
    return -(mu + sigma * norm.ppf(1 - confidence))


def portfolio_returns(returns: pd.DataFrame, weights: np.ndarray) -> pd.Series:
    """Daily returns of a fixed-weight portfolio."""
    return returns @ weights


def summary_table(returns: pd.DataFrame, risk_free: float = 0.0) -> pd.DataFrame:
    """Per-asset summary: return, volatility, Sharpe, VaR, CVaR."""
    rows = {}
    for col in returns.columns:
        r = returns[col]
        rows[col] = {
            "Ann. return": annualized_return(r),
            "Ann. volatility": annualized_volatility(r),
            "Sharpe": sharpe_ratio(r, risk_free),
            "VaR 95% (1d)": historical_var(r),
            "CVaR 95% (1d)": historical_cvar(r),
        }
    return pd.DataFrame(rows).T
