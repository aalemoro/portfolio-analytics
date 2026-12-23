"""Shared fixtures. The package is used from a checkout (there is nothing to
install), so the repository root goes on the import path, as the example does."""

import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from portfolio import daily_returns, load_sample_prices  # noqa: E402


@pytest.fixture(scope="session")
def sample_prices() -> pd.DataFrame:
    return load_sample_prices()


@pytest.fixture(scope="session")
def sample_returns(sample_prices) -> pd.DataFrame:
    return daily_returns(sample_prices)


def returns_with(mean, cov, n_days: int = 400, seed: int = 0) -> pd.DataFrame:
    """Daily returns whose sample mean and sample covariance, once annualized,
    are exactly `mean` and `cov`: closed-form answers can then be compared
    with what the optimizer finds."""
    mean = np.asarray(mean, dtype=float)
    cov = np.asarray(cov, dtype=float)
    rng = np.random.default_rng(seed)
    z = rng.standard_normal((n_days, len(mean)))
    z -= z.mean(axis=0)
    # Whiten the draws so that their sample covariance is the identity.
    z = z @ np.linalg.inv(np.linalg.cholesky(np.cov(z, rowvar=False))).T
    daily = z @ np.linalg.cholesky(cov / 252).T + mean / 252
    return pd.DataFrame(daily, columns=[f"A{i}" for i in range(len(mean))])


@pytest.fixture
def fake_yfinance(monkeypatch, sample_prices):
    """A stand-in for the yfinance module that answers `download` from the
    bundled sample prices, in the shape yfinance returns, and keeps the
    arguments it was called with. No test reaches Yahoo Finance."""
    calls = []

    def download(tickers, start=None, end=None, auto_adjust=None, progress=None, **kwargs):
        calls.append({"tickers": tickers, "start": start, "end": end,
                      "auto_adjust": auto_adjust, "progress": progress, **kwargs})
        names = [tickers] if isinstance(tickers, str) else list(tickers)
        close = sample_prices.iloc[:, : len(names)].copy()
        close.columns = names
        close = close.loc[start:end] if start or end else close
        frames = {"Close": close, "Volume": close * 0 + 1_000}
        return pd.concat(frames, axis=1)

    module = types.ModuleType("yfinance")
    module.download = download
    module.calls = calls
    monkeypatch.setitem(sys.modules, "yfinance", module)
    return module
