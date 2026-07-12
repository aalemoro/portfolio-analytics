# Portfolio Analytics

Python toolkit for portfolio analysis: pull market data, measure risk (Sharpe, VaR, CVaR, drawdown), and find optimal allocations with Markowitz mean-variance optimization — including the full efficient frontier.

Second project in my finance-through-code series (after the [DCF valuation tool](https://github.com/alessandrogaudio03-wq/dcf-valuation-tool)): the goal here was to implement the portfolio theory I study at Bocconi from scratch with `scipy`, rather than calling a black-box library, so every formula is visible and defensible.

![Efficient frontier](efficient_frontier.png)

## What it does

**Data** (`portfolio/data.py`)
- `fetch_prices()` — daily adjusted prices from Yahoo Finance via `yfinance`
- `load_sample_prices()` — bundled offline dataset so examples run anywhere. *The sample data is simulated* (correlated geometric Brownian motion), clearly labeled as such.

**Risk & performance metrics** (`portfolio/metrics.py`)
- Annualized return and volatility, Sharpe ratio, maximum drawdown
- Value at Risk, three ways: historical, Conditional VaR (expected shortfall), and parametric (Gaussian) — reported side by side because the normality assumption behind parametric VaR deserves to be checked, not trusted

**Optimization** (`portfolio/optimizer.py`)
- Long-only, fully-invested mean-variance optimization with `scipy` SLSQP
- Maximum Sharpe (tangency) portfolio and global minimum-variance portfolio
- Efficient frontier: minimum volatility for each target return
- Random portfolio cloud for visual context

## Usage

```python
from portfolio import (fetch_prices, daily_returns, summary_table,
                       max_sharpe_weights, plot_efficient_frontier)

prices = fetch_prices(["AAPL", "MSFT", "JPM", "XOM", "KO"], start="2023-01-01")
returns = daily_returns(prices)

print(summary_table(returns, risk_free=0.02))
print(max_sharpe_weights(returns, risk_free=0.02))
plot_efficient_frontier(returns, risk_free=0.02, save_path="frontier.png")
```

Or run the offline example:

```bash
python examples/example_portfolio.py
```

Sample output (simulated data):

```
Max Sharpe portfolio
  Ann. return:       23.01%
  Ann. volatility:   14.34%
  Sharpe:              1.47
  Max drawdown:     -14.12%
  VaR 95% (1d):       1.42%   [parametric: 1.39%]
  CVaR 95% (1d):      1.80%
```

## Project structure

```
portfolio/
├── data.py        # market data (yfinance) + offline sample loader
├── metrics.py     # returns, Sharpe, drawdown, VaR / CVaR
├── optimizer.py   # Markowitz: max Sharpe, min vol, efficient frontier
└── plotting.py    # frontier chart with random-portfolio cloud
examples/
└── example_portfolio.py
data/
└── sample_prices.csv        # simulated, for offline demos
generate_sample_data.py      # script that produced the sample dataset
```

## Requirements

Python 3.10+:

```bash
pip install -r requirements.txt        # pandas, numpy, scipy, matplotlib
pip install yfinance                   # only needed for live data
```

## Limitations & possible extensions

Deliberate simplifications: long-only constraint, sample covariance (no shrinkage), historical means as expected returns — the classic weakness of mean-variance in practice. Natural extensions: Ledoit-Wolf covariance shrinkage, transaction costs, rolling backtests of the optimized weights, and Black-Litterman views.

## Author

Alessandro Gaudio — BSc Economics, Management & Computer Science @ Bocconi University
