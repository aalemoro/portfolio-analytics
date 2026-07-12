"""Portfolio analytics: market data, risk metrics, mean-variance optimization."""

from .data import fetch_prices, load_sample_prices
from .metrics import (
    daily_returns,
    annualized_return,
    annualized_volatility,
    sharpe_ratio,
    max_drawdown,
    historical_var,
    historical_cvar,
    parametric_var,
    portfolio_returns,
    summary_table,
)
from .optimizer import (
    max_sharpe_weights,
    min_volatility_weights,
    efficient_frontier,
    random_portfolios,
    portfolio_performance,
    annualized_inputs,
)
from .plotting import plot_efficient_frontier

__all__ = [
    "fetch_prices", "load_sample_prices",
    "daily_returns", "annualized_return", "annualized_volatility",
    "sharpe_ratio", "max_drawdown", "historical_var", "historical_cvar",
    "parametric_var", "portfolio_returns", "summary_table",
    "max_sharpe_weights", "min_volatility_weights", "efficient_frontier",
    "random_portfolios", "portfolio_performance", "annualized_inputs",
    "plot_efficient_frontier",
]
