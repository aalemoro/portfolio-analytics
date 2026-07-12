"""Efficient frontier visualization."""

import numpy as np
import pandas as pd

from .metrics import sharpe_ratio, portfolio_returns
from .optimizer import (
    efficient_frontier,
    max_sharpe_weights,
    min_volatility_weights,
    portfolio_performance,
    annualized_inputs,
    random_portfolios,
)


def plot_efficient_frontier(returns: pd.DataFrame, risk_free: float = 0.0,
                            save_path: str | None = None):
    """Random-portfolio cloud, efficient frontier, and the two key portfolios."""
    import matplotlib.pyplot as plt

    mean, cov = annualized_inputs(returns)

    cloud_rets, cloud_vols = random_portfolios(returns)
    cloud_sharpes = (cloud_rets - risk_free) / cloud_vols

    frontier = efficient_frontier(returns)
    f_vols = [p.vol for p in frontier]
    f_rets = [p.ret for p in frontier]

    w_sharpe = max_sharpe_weights(returns, risk_free)
    w_minvol = min_volatility_weights(returns)
    sharpe_pt = portfolio_performance(w_sharpe, mean, cov)
    minvol_pt = portfolio_performance(w_minvol, mean, cov)

    fig, ax = plt.subplots(figsize=(9, 6))
    sc = ax.scatter(cloud_vols, cloud_rets, c=cloud_sharpes, cmap="viridis",
                    s=8, alpha=0.45)
    fig.colorbar(sc, ax=ax, label="Sharpe ratio")

    ax.plot(f_vols, f_rets, color="crimson", linewidth=2.2, label="Efficient frontier")
    ax.scatter(*reversed(sharpe_pt), marker="*", s=380, color="gold",
               edgecolors="black", zorder=5, label="Max Sharpe")
    ax.scatter(*reversed(minvol_pt), marker="D", s=120, color="deepskyblue",
               edgecolors="black", zorder=5, label="Min volatility")

    ax.set_xlabel("Annualized volatility")
    ax.set_ylabel("Annualized return")
    ax.set_title("Efficient frontier — long-only portfolios")
    ax.legend()
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150)
    return fig
