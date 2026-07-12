"""
Generate the bundled sample dataset: 5 assets, 3 years of daily prices,
correlated geometric Brownian motion. Run once; the CSV is committed so the
examples work offline. Data is SIMULATED, not real market history.
"""

import numpy as np
import pandas as pd

rng = np.random.default_rng(21)

assets = ["TECH_A", "TECH_B", "BANK_C", "ENERGY_D", "STAPLES_E"]
mu = np.array([0.16, 0.12, 0.09, 0.07, 0.06])        # annual drift
sigma = np.array([0.30, 0.26, 0.22, 0.28, 0.14])     # annual volatility

corr = np.array([
    [1.00, 0.65, 0.35, 0.20, 0.15],
    [0.65, 1.00, 0.30, 0.18, 0.12],
    [0.35, 0.30, 1.00, 0.35, 0.30],
    [0.20, 0.18, 0.35, 1.00, 0.25],
    [0.15, 0.12, 0.30, 0.25, 1.00],
])
cov = np.outer(sigma, sigma) * corr

n_days = 756  # ~3 years
dt = 1 / 252
chol = np.linalg.cholesky(cov)
z = rng.standard_normal((n_days, len(assets)))
daily = (mu - 0.5 * sigma**2) * dt + (z @ chol.T) * np.sqrt(dt)

prices = 100 * np.exp(np.cumsum(daily, axis=0))
dates = pd.bdate_range(end="2026-06-30", periods=n_days)

df = pd.DataFrame(prices, index=dates, columns=assets).round(4)
df.index.name = "Date"
df.to_csv("data/sample_prices.csv")
print(df.tail(3))
print(f"\nSaved {len(df)} rows to data/sample_prices.csv")
