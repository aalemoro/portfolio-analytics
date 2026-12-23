# Portfolio Analytics

Python toolkit for portfolio analysis: pull market data, measure risk (Sharpe, VaR, CVaR, drawdown), and find optimal allocations with Markowitz mean-variance optimization — including the full efficient frontier.

Second project in my finance-through-code series (after the [DCF valuation tool](https://github.com/aalemoro/dcf-valuation-tool)): the goal here was to implement the portfolio theory I study at Bocconi from scratch with `scipy`, rather than calling a black-box library, so every formula is visible and defensible.

![Efficient frontier of the five simulated assets: the random long-only portfolios, the frontier, the maximum-Sharpe and the minimum-volatility portfolios](docs/efficient_frontier.png)

The picture is the one the example below writes, from the simulated sample data.

## Quick start

Python 3.10 or newer. Nothing to install besides the four libraries:

```bash
git clone https://github.com/aalemoro/portfolio-analytics.git
cd portfolio-analytics
pip install -r requirements.txt
python examples/example_portfolio.py
```

The example needs no network: it reads the bundled sample prices, which are **simulated**, prints the figures below and writes `efficient_frontier.png` into the current folder.

```
Per-asset metrics (sample data, 3 years daily):

           Ann. return  Ann. volatility  Sharpe  VaR 95% (1d)  CVaR 95% (1d)
TECH_A          0.3892           0.3014  1.2247        0.0306         0.0389
TECH_B          0.1817           0.2545  0.6352        0.0264         0.0323
BANK_C          0.2059           0.2175  0.8545        0.0212         0.0271
ENERGY_D        0.0082           0.2796 -0.0420        0.0288         0.0341
STAPLES_E       0.1546           0.1343  1.0021        0.0129         0.0170

Optimal weights (long-only):

           Max Sharpe  Min Volatility
TECH_A         0.3131          0.0168
TECH_B         0.0000          0.1310
BANK_C         0.1370          0.0867
ENERGY_D       0.0000          0.0589
STAPLES_E      0.5500          0.7065

Max Sharpe portfolio
  Ann. return:       23.01%
  Ann. volatility:   14.34%
  Sharpe:              1.47
  Max drawdown:     -14.12%
  VaR 95% (1d):       1.42%   [parametric: 1.39%]
  CVaR 95% (1d):      1.80%

Min Volatility portfolio
  Ann. return:       16.14%
  Ann. volatility:   12.17%
  Sharpe:              1.16
  Max drawdown:     -15.57%
  VaR 95% (1d):       1.20%   [parametric: 1.20%]
  CVaR 95% (1d):      1.52%

Efficient frontier saved to efficient_frontier.png
```

A test runs the example and compares its output with this block, so the block is what the code prints. The last digit of a weight can differ with another version of SciPy.

## Usage

With real prices from Yahoo Finance (this needs `pip install yfinance` and a connection):

```python
from portfolio import (fetch_prices, daily_returns, summary_table,
                       max_sharpe_weights, plot_efficient_frontier)

prices = fetch_prices(["AAPL", "MSFT", "JPM", "XOM", "KO"], start="2023-01-01")
returns = daily_returns(prices)

print(summary_table(returns, risk_free=0.02))
print(max_sharpe_weights(returns, risk_free=0.02))
plot_efficient_frontier(returns, risk_free=0.02, save_path="frontier.png")
```

The package is used from a checkout: run your script from the repository root, or put the root on `sys.path` as the example does.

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

### Two annual returns

The code annualizes a return in two ways, and the example prints both under the label "Ann. return":

- `annualized_return()`, and with it `summary_table()` and `sharpe_ratio()`, **compounds**: what the series grew to, scaled to 252 days (geometric).
- `annualized_inputs()`, and with it the optimizer and the two portfolio blocks of the example, takes the **mean daily return times 252** (arithmetic), the usual input of mean-variance optimization.

On the sample data `TECH_A` returns 38.92% a year by the first and 37.43% by the second. The maximum-Sharpe portfolio returns 23.01% by the second, as printed above, and 24.57% compounded; its Sharpe ratio is 1.47 or 1.57 accordingly. Compare a figure only with figures of the same kind.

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
tests/                       # see Tests
docs/
└── efficient_frontier.png   # the picture above
```

## Requirements

Python 3.10+:

```bash
pip install -r requirements.txt        # pandas, numpy, scipy, matplotlib
pip install yfinance                   # only needed for live data
```

## Tests

```bash
pip install pytest
python -m pytest
```

The tests compare the metrics with values worked out by hand, and the optimizer with portfolios that have a closed form (the minimum variance of two assets, the tangency portfolio of uncorrelated assets) and with its own random cloud, which must never beat the frontier. They rerun `generate_sample_data.py` and compare the result with the committed prices, run the example against the output shown above, and run the usage snippet with a stand-in for `yfinance` that answers from the sample prices. CI runs them on Python 3.10 and 3.12, and once more with the oldest versions that `requirements.txt` allows. A job started by hand runs the usage snippet against Yahoo Finance itself.

## Limitations & possible extensions

Deliberate simplifications: long-only constraint, sample covariance (no shrinkage), historical means as expected returns — the classic weakness of mean-variance in practice. Natural extensions: Ledoit-Wolf covariance shrinkage, transaction costs, rolling backtests of the optimized weights, and Black-Litterman views.

Worth knowing before relying on a figure:

- **The sample prices are simulated.** Every number in this README describes five invented assets, not a market.
- **Everything is in-sample.** The optimal weights are fitted to the same returns they are judged on; nothing here tests them on later data.
- **A fixed-weight portfolio is rebalanced every day at no cost.** `portfolio_returns()` applies the same weights to each day's returns.
- **VaR and CVaR are one-day figures** at the chosen confidence, read from the empirical distribution (with numpy's interpolated percentile) or from a normal fit. Nothing scales them to longer horizons.
- **`max_drawdown()` needs the starting value.** Given a value series built from returns, it misses a loss on the first day unless the initial value is put in front, as the example does.
- **`fetch_prices()` depends on `yfinance`**, an unofficial client of Yahoo Finance that can change or be refused; Yahoo's terms of use apply to the data. The tests exercise it against a stand-in. The usage snippet was also run as written against Yahoo Finance, in a [CI run of 23 December 2026](https://github.com/aalemoro/portfolio-analytics/actions/runs/51261726836) with yfinance 1.9.0. On a fresh machine yfinance lost one ticker of the five in each of three runs (`OperationalError('database is locked')`), which is why `fetch_prices()` asks once more for a ticker that comes back empty and names it in an error if it stays empty.

For study and research. Not investment advice.

## Author

Alessandro Gaudio

Built with AI assistance.
