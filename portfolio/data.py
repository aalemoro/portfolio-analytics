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
    if data.empty:
        raise RuntimeError(f"Yahoo Finance returned no prices for {', '.join(tickers)}")
    prices = data["Close"] if isinstance(data.columns, pd.MultiIndex) else data[["Close"]]

    # yfinance reports a ticker it could not download on the console and
    # leaves its column empty. Dropping incomplete rows would then drop every
    # row and hand back an empty table. Ask once more for each such ticker, on
    # its own, and if it is still empty say which one is missing.
    missing = [column for column in prices.columns if prices[column].isna().all()]
    if missing and isinstance(data.columns, pd.MultiIndex):
        prices = prices.copy()
        for ticker in missing:
            again = yf.download(ticker, start=start, end=end, auto_adjust=True, progress=False)
            if again.empty:
                continue
            close = again["Close"]
            prices[ticker] = close.iloc[:, 0] if isinstance(close, pd.DataFrame) else close
        missing = [column for column in missing if prices[column].isna().all()]
    if missing:
        raise RuntimeError(
            f"no prices for {', '.join(map(str, missing))}: the symbol may be wrong, or its "
            "download failed (yfinance prints the reason)"
        )
    return prices.dropna(how="all").ffill().dropna()


def load_sample_prices() -> pd.DataFrame:
    """Load the bundled simulated price dataset (5 assets, ~3 years, daily)."""
    prices = pd.read_csv(SAMPLE_PATH, index_col=0, parse_dates=True)
    return prices
