"""
Worked example: risk metrics + mean-variance optimization on the bundled
sample dataset (simulated prices, 5 assets, ~3 years daily).

For real data, replace load_sample_prices() with:
    prices = fetch_prices(["AAPL", "MSFT", "JPM", "XOM", "KO"], start="2023-01-01")

Run from the repository root:
    python examples/example_portfolio.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from portfolio import (
    load_sample_prices, daily_returns, summary_table,
    max_sharpe_weights, min_volatility_weights,
    portfolio_returns, portfolio_performance, annualized_inputs,
    sharpe_ratio, max_drawdown, historical_var, historical_cvar, parametric_var,
    plot_efficient_frontier,
)

RISK_FREE = 0.02  # annual risk-free rate assumption

# ---------------------------------------------------------------------------
# 1. Load prices and compute per-asset risk metrics
# ---------------------------------------------------------------------------
prices = load_sample_prices()
returns = daily_returns(prices)

print("\nPer-asset metrics (sample data, 3 years daily):\n")
print(summary_table(returns, risk_free=RISK_FREE).round(4).to_string())

# ---------------------------------------------------------------------------
# 2. Optimize: max Sharpe and min volatility portfolios
# ---------------------------------------------------------------------------
mean, cov = annualized_inputs(returns)

w_sharpe = max_sharpe_weights(returns, risk_free=RISK_FREE)
w_minvol = min_volatility_weights(returns)

weights_df = pd.DataFrame(
    {"Max Sharpe": w_sharpe, "Min Volatility": w_minvol},
    index=returns.columns,
).round(4)
print("\nOptimal weights (long-only):\n")
print(weights_df.to_string())

for label, w in [("Max Sharpe", w_sharpe), ("Min Volatility", w_minvol)]:
    ret, vol = portfolio_performance(w, mean, cov)
    pr = portfolio_returns(returns, w)
    # Value of 1 invested on the first day. The starting value comes first, so
    # that a loss on the very first day counts as a drawdown too.
    start = pd.Series([1.0], index=[prices.index[0]])
    port_value = pd.concat([start, (1 + pr).cumprod()])
    print(f"\n{label} portfolio")
    print(f"  Ann. return:     {ret:8.2%}")
    print(f"  Ann. volatility: {vol:8.2%}")
    print(f"  Sharpe:          {(ret - RISK_FREE) / vol:8.2f}")
    print(f"  Max drawdown:    {max_drawdown(port_value):8.2%}")
    print(f"  VaR 95% (1d):    {historical_var(pr):8.2%}   "
          f"[parametric: {parametric_var(pr):.2%}]")
    print(f"  CVaR 95% (1d):   {historical_cvar(pr):8.2%}")

# ---------------------------------------------------------------------------
# 3. Efficient frontier plot
# ---------------------------------------------------------------------------
plot_efficient_frontier(returns, risk_free=RISK_FREE,
                        save_path="efficient_frontier.png")
print("\nEfficient frontier saved to efficient_frontier.png")
