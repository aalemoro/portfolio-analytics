"""
Mean-variance portfolio optimization (Markowitz).

Long-only, fully-invested portfolios: weights sum to 1, each weight in [0, 1].
Optimization uses scipy's SLSQP on annualized inputs.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from .metrics import TRADING_DAYS


@dataclass
class FrontierPoint:
    ret: float
    vol: float
    weights: np.ndarray


def annualized_inputs(returns: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Annualized mean return vector and covariance matrix from daily returns.

    The mean is arithmetic: the mean daily return times 252, the input of
    mean-variance optimization. It is not the geometric return that
    metrics.annualized_return gives for the same series.
    """
    mean = returns.mean().values * TRADING_DAYS
    cov = returns.cov().values * TRADING_DAYS
    return mean, cov


def portfolio_performance(weights, mean, cov) -> tuple[float, float]:
    """(annualized return, annualized volatility) of a weight vector, the
    return being the arithmetic one of annualized_inputs."""
    ret = float(weights @ mean)
    vol = float(np.sqrt(weights @ cov @ weights))
    return ret, vol


def _optimize(objective, n_assets, constraints=()):
    base = [{"type": "eq", "fun": lambda w: w.sum() - 1}]
    result = minimize(
        objective,
        x0=np.full(n_assets, 1 / n_assets),
        method="SLSQP",
        bounds=[(0.0, 1.0)] * n_assets,
        constraints=base + list(constraints),
    )
    if not result.success:
        raise RuntimeError(f"Optimization failed: {result.message}")
    return result.x


def max_sharpe_weights(returns: pd.DataFrame, risk_free: float = 0.0) -> np.ndarray:
    """Weights of the tangency (maximum Sharpe ratio) portfolio."""
    mean, cov = annualized_inputs(returns)

    def neg_sharpe(w):
        ret, vol = portfolio_performance(w, mean, cov)
        return -(ret - risk_free) / vol

    return _optimize(neg_sharpe, len(mean))


def min_volatility_weights(returns: pd.DataFrame) -> np.ndarray:
    """Weights of the global minimum-variance portfolio."""
    mean, cov = annualized_inputs(returns)
    return _optimize(lambda w: w @ cov @ w, len(mean))


def efficient_frontier(returns: pd.DataFrame, n_points: int = 30) -> list[FrontierPoint]:
    """Minimum-volatility portfolio for each target return between the
    global-min-variance return and the best single-asset return."""
    mean, cov = annualized_inputs(returns)
    n = len(mean)

    w_min = min_volatility_weights(returns)
    ret_low, _ = portfolio_performance(w_min, mean, cov)
    ret_high = mean.max()

    frontier = []
    for target in np.linspace(ret_low, ret_high, n_points):
        constraint = {"type": "eq", "fun": lambda w, t=target: w @ mean - t}
        weights = _optimize(lambda w: w @ cov @ w, n, [constraint])
        ret, vol = portfolio_performance(weights, mean, cov)
        frontier.append(FrontierPoint(ret=ret, vol=vol, weights=weights))
    return frontier


def random_portfolios(returns: pd.DataFrame, n: int = 3000, seed: int = 42):
    """Random long-only portfolios — the 'cloud' behind the frontier plot."""
    mean, cov = annualized_inputs(returns)
    rng = np.random.default_rng(seed)
    weights = rng.dirichlet(np.ones(len(mean)), size=n)
    rets = weights @ mean
    vols = np.sqrt(np.einsum("ij,jk,ik->i", weights, cov, weights))
    return rets, vols
