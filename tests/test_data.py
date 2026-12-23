"""The bundled sample prices, the script that made them, and fetch_prices
against a stand-in for yfinance (no test reaches Yahoo Finance)."""

import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from portfolio import fetch_prices, load_sample_prices
from tests.conftest import ROOT


def test_sample_prices_are_five_assets_over_three_years(sample_prices):
    assert sample_prices.shape == (756, 5)
    assert list(sample_prices.columns) == ["TECH_A", "TECH_B", "BANK_C", "ENERGY_D", "STAPLES_E"]
    assert isinstance(sample_prices.index, pd.DatetimeIndex)
    assert sample_prices.index.is_monotonic_increasing and sample_prices.index.is_unique
    assert sample_prices.index[0] == pd.Timestamp("2023-08-08")
    assert sample_prices.index[-1] == pd.Timestamp("2026-06-30")
    assert (sample_prices.index.day_of_week < 5).all()
    assert not sample_prices.isna().any().any()
    assert (sample_prices > 0).all().all()


def test_loading_twice_gives_separate_tables():
    first = load_sample_prices()
    first.iloc[0, 0] = -1.0
    assert load_sample_prices().iloc[0, 0] > 0


def test_the_script_reproduces_the_sample_prices(tmp_path, sample_prices):
    # The README calls generate_sample_data.py the script that produced the
    # dataset: run it in an empty folder and compare with the committed file.
    (tmp_path / "data").mkdir()
    subprocess.run([sys.executable, str(ROOT / "generate_sample_data.py")], cwd=tmp_path,
                   check=True, capture_output=True)
    made = pd.read_csv(tmp_path / "data" / "sample_prices.csv", index_col=0, parse_dates=True)
    assert list(made.columns) == list(sample_prices.columns)
    assert made.index.equals(sample_prices.index)
    # Prices are written with four decimals.
    np.testing.assert_allclose(made.values, sample_prices.values, rtol=0, atol=1.5e-4)


def test_fetch_prices_returns_the_close_of_each_ticker(fake_yfinance, sample_prices):
    prices = fetch_prices(["AAA", "BBB", "CCC"], start="2024-01-01", end="2024-03-01")
    assert list(prices.columns) == ["AAA", "BBB", "CCC"]
    assert prices.index[0] >= pd.Timestamp("2024-01-01")
    assert prices.index[-1] <= pd.Timestamp("2024-03-01")
    expected = sample_prices.loc["2024-01-01":"2024-03-01"].iloc[:, :3]
    assert (prices.values == expected.values).all()

    call = fake_yfinance.calls[0]
    assert call["tickers"] == ["AAA", "BBB", "CCC"]
    assert call["start"] == "2024-01-01" and call["end"] == "2024-03-01"
    # Adjusted prices, so that dividends and splits do not look like losses.
    assert call["auto_adjust"] is True
    assert call["progress"] is False


def test_fetch_prices_fills_gaps_and_drops_days_before_the_last_listing(fake_yfinance, monkeypatch):
    days = pd.bdate_range("2024-01-01", periods=5)
    close = pd.DataFrame({"OLD": [10.0, np.nan, 12.0, np.nan, 14.0],
                          "NEW": [np.nan, np.nan, 5.0, 5.5, 6.0]}, index=days)
    monkeypatch.setattr(fake_yfinance, "download",
                        lambda *args, **kwargs: pd.concat({"Close": close}, axis=1))
    prices = fetch_prices(["OLD", "NEW"], start="2024-01-01")
    # The day with no price at all goes; a missing price takes the one before
    # it; the day before NEW has any price goes.
    assert list(prices.index) == [days[2], days[3], days[4]]
    assert prices["OLD"].tolist() == [12.0, 12.0, 14.0]
    assert prices["NEW"].tolist() == [5.0, 5.5, 6.0]


def test_fetch_prices_with_columns_that_are_not_grouped_by_ticker(fake_yfinance, monkeypatch):
    # Some versions of yfinance return plain columns for a single ticker.
    days = pd.bdate_range("2024-01-01", periods=3)
    flat = pd.DataFrame({"Open": [1.0, 2.0, 3.0], "Close": [1.5, 2.5, 3.5]}, index=days)
    monkeypatch.setattr(fake_yfinance, "download", lambda *args, **kwargs: flat)
    prices = fetch_prices(["ONE"], start="2024-01-01")
    assert list(prices.columns) == ["Close"]
    assert prices["Close"].tolist() == [1.5, 2.5, 3.5]


def partial_download(close: pd.DataFrame, later: dict):
    """A yfinance.download that answers a request for several tickers with
    `close`, and a request for one ticker with what `later` holds for it."""
    calls = []

    def download(tickers, **kwargs):
        calls.append(tickers)
        if isinstance(tickers, str):
            frame = later.get(tickers, pd.DataFrame())
            return frame if frame.empty else pd.concat({"Close": frame}, axis=1)
        return pd.concat({"Close": close}, axis=1)

    return download, calls


def test_fetch_prices_asks_again_for_a_ticker_that_came_back_empty(fake_yfinance, monkeypatch):
    # What yfinance 1.9.0 returned in CI on 23 December 2026 when the download
    # of one ticker out of five failed: its column, with no price in it. The
    # table used to come back empty, and the first metric divided by zero.
    days = pd.bdate_range("2024-01-01", periods=3)
    close = pd.DataFrame({"AAPL": [10.0, 11.0, 12.0], "JPM": [np.nan] * 3, "KO": [5.0, 5.0, 6.0]}, index=days)
    download, calls = partial_download(close, {"JPM": pd.DataFrame({"JPM": [7.0, 8.0, 9.0]}, index=days)})
    monkeypatch.setattr(fake_yfinance, "download", download)

    prices = fetch_prices(["AAPL", "JPM", "KO"], start="2024-01-01")
    assert calls == [["AAPL", "JPM", "KO"], "JPM"]
    assert list(prices.columns) == ["AAPL", "JPM", "KO"]
    assert prices["JPM"].tolist() == [7.0, 8.0, 9.0]
    assert prices["AAPL"].tolist() == [10.0, 11.0, 12.0]


def test_fetch_prices_names_a_ticker_that_stays_empty(fake_yfinance, monkeypatch):
    days = pd.bdate_range("2024-01-01", periods=3)
    close = pd.DataFrame({"AAPL": [10.0, 11.0, 12.0], "NOPE": [np.nan] * 3, "ZZZZ": [np.nan] * 3}, index=days)
    still_empty = pd.DataFrame({"ZZZZ": [np.nan] * 3}, index=days)
    download, calls = partial_download(close, {"ZZZZ": still_empty})
    monkeypatch.setattr(fake_yfinance, "download", download)

    with pytest.raises(RuntimeError, match="no prices for NOPE, ZZZZ"):
        fetch_prices(["AAPL", "NOPE", "ZZZZ"], start="2024-01-01")
    assert calls == [["AAPL", "NOPE", "ZZZZ"], "NOPE", "ZZZZ"]


def test_fetch_prices_says_when_nothing_came_back(fake_yfinance, monkeypatch):
    monkeypatch.setattr(fake_yfinance, "download", lambda *args, **kwargs: pd.DataFrame())
    with pytest.raises(RuntimeError, match="no prices for AAPL, MSFT"):
        fetch_prices(["AAPL", "MSFT"], start="2024-01-01")


def test_fetch_prices_says_how_to_get_yfinance(monkeypatch):
    monkeypatch.setitem(sys.modules, "yfinance", None)
    with pytest.raises(ImportError, match="pip install yfinance"):
        fetch_prices(["AAPL"], start="2024-01-01")
