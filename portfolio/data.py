"""
Market data loading.

Two entry points:
- fetch_prices(): pulls adjusted close prices from Yahoo Finance (requires
  internet and the `yfinance` package). Use this for real analysis.
- load_sample_prices(): loads the bundled sample dataset so the examples and
  tests run offline. The sample data is SIMULATED (correlated geometric
  Brownian motion with plausible parameters), not real market history.
"""

from pathlib import Path

import pandas as pd

SAMPLE_PATH = Path(__file__).resolve().parents[1] / "data" / "sample_prices.csv"


def fetch_prices(tickers: list[str], start: str, end: str | None = None) -> pd.DataFrame:
    """Download daily adjusted close prices from Yahoo Finance.

    Example:
        prices = fetch_prices(["AAPL", "MSFT", "JPM"], start="2021-01-01")
    """
    try:
        import yfinance as yf
    except ImportError as exc:
        raise ImportError(
            "yfinance is required for live data: pip install yfinance"
        ) from exc

    data = yf.download(tickers, start=start, end=end, auto_adjust=True, progress=False)
    prices = data["Close"] if isinstance(data.columns, pd.MultiIndex) else data[["Close"]]
    return prices.dropna(how="all").ffill().dropna()


def load_sample_prices() -> pd.DataFrame:
    """Load the bundled simulated price dataset (5 assets, ~3 years, daily)."""
    prices = pd.read_csv(SAMPLE_PATH, index_col=0, parse_dates=True)
    return prices
