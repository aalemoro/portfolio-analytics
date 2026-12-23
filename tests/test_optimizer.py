"""The optimizer against closed-form portfolios and against its own cloud."""

import numpy as np
import pytest

from portfolio import (
    annualized_inputs, efficient_frontier, max_sharpe_weights,
    min_volatility_weights, portfolio_performance, random_portfolios,
)
from tests.conftest import returns_with

RISK_FREE = 0.02


def test_annualized_inputs_scale_by_252(sample_returns):
    mean, cov = annualized_inputs(sample_returns)
    assert mean == pytest.approx(sample_returns.mean().values * 252)
    assert cov == pytest.approx(sample_returns.cov().values * 252)


def test_the_helper_gives_the_inputs_it_was_asked_for():
    mean = [0.10, 0.04]
    cov = [[0.04, 0.006], [0.006, 0.01]]
    got_mean, got_cov = annualized_inputs(returns_with(mean, cov))
    assert got_mean == pytest.approx(mean)
    assert got_cov == pytest.approx(np.array(cov))


def test_portfolio_performance_of_two_assets():
    mean = np.array([0.10, 0.04])
    cov = np.array([[0.04, 0.006], [0.006, 0.01]])
    ret, vol = portfolio_performance(np.array([0.5, 0.5]), mean, cov)
    assert ret == pytest.approx(0.07)
    assert vol == pytest.approx((0.25 * 0.04 + 0.25 * 0.01 + 2 * 0.25 * 0.006) ** 0.5)


@pytest.mark.parametrize("rho", [-0.5, 0.0, 0.3])
def test_minimum_variance_of_two_assets(rho):
    # w1 = (s2^2 - rho s1 s2) / (s1^2 + s2^2 - 2 rho s1 s2)
    s1, s2 = 0.20, 0.10
    cov = [[s1**2, rho * s1 * s2], [rho * s1 * s2, s2**2]]
    weights = min_volatility_weights(returns_with([0.08, 0.05], cov))
    w1 = (s2**2 - rho * s1 * s2) / (s1**2 + s2**2 - 2 * rho * s1 * s2)
    assert weights == pytest.approx([w1, 1 - w1], abs=2e-3)


def test_minimum_variance_stays_long_only():
    # With a correlation of 0.9 the unconstrained answer shorts the riskier
    # asset (w1 = -0.5); long-only, everything goes into the other one.
    s1, s2, rho = 0.20, 0.10, 0.9
    cov = [[s1**2, rho * s1 * s2], [rho * s1 * s2, s2**2]]
    weights = min_volatility_weights(returns_with([0.08, 0.05], cov))
    assert weights == pytest.approx([0.0, 1.0], abs=2e-3)


def test_tangency_portfolio_of_uncorrelated_assets():
    # With no correlation the weights are proportional to (mean - rf) / variance.
    mean = np.array([0.10, 0.07, 0.05])
    variance = np.array([0.04, 0.0225, 0.01])
    weights = max_sharpe_weights(returns_with(mean, np.diag(variance)), risk_free=RISK_FREE)
    expected = (mean - RISK_FREE) / variance
    assert weights == pytest.approx(expected / expected.sum(), abs=3e-3)


def test_weights_are_long_only_and_fully_invested(sample_returns):
    for weights in (max_sharpe_weights(sample_returns, RISK_FREE), min_volatility_weights(sample_returns)):
        assert weights.sum() == pytest.approx(1.0)
        assert (weights >= -1e-9).all() and (weights <= 1 + 1e-9).all()


def test_no_random_portfolio_beats_the_two_optima(sample_returns):
    mean, cov = annualized_inputs(sample_returns)
    cloud_returns, cloud_vols = random_portfolios(sample_returns)

    best_return, best_vol = portfolio_performance(max_sharpe_weights(sample_returns, RISK_FREE), mean, cov)
    assert (best_return - RISK_FREE) / best_vol >= ((cloud_returns - RISK_FREE) / cloud_vols).max()

    _, lowest_vol = portfolio_performance(min_volatility_weights(sample_returns), mean, cov)
    assert lowest_vol <= cloud_vols.min()


def test_the_sample_portfolios_of_the_readme(sample_returns):
    weights = max_sharpe_weights(sample_returns, RISK_FREE)
    assert weights == pytest.approx([0.3131, 0.0, 0.1370, 0.0, 0.5500], abs=2e-3)
    mean, cov = annualized_inputs(sample_returns)
    ret, vol = portfolio_performance(weights, mean, cov)
    assert ret == pytest.approx(0.2301, abs=5e-4)
    assert vol == pytest.approx(0.1434, abs=5e-4)


def test_a_risk_free_rate_above_every_return_still_gives_a_portfolio(sample_returns):
    weights = max_sharpe_weights(sample_returns, risk_free=0.9)
    assert weights.sum() == pytest.approx(1.0)
    assert (weights >= -1e-9).all()


def test_efficient_frontier_runs_from_minimum_variance_to_the_best_asset(sample_returns):
    mean, cov = annualized_inputs(sample_returns)
    frontier = efficient_frontier(sample_returns, n_points=12)
    assert len(frontier) == 12

    returns = [point.ret for point in frontier]
    vols = [point.vol for point in frontier]
    _, lowest_vol = portfolio_performance(min_volatility_weights(sample_returns), mean, cov)
    assert vols[0] == pytest.approx(lowest_vol, abs=1e-4)
    assert returns[-1] == pytest.approx(mean.max(), abs=1e-6)
    assert vols[-1] == pytest.approx(cov[mean.argmax(), mean.argmax()] ** 0.5, abs=1e-4)

    assert returns == pytest.approx(np.linspace(returns[0], mean.max(), 12), abs=1e-6)
    assert all(later >= earlier - 1e-6 for earlier, later in zip(vols, vols[1:]))
    for point in frontier:
        assert point.weights.sum() == pytest.approx(1.0)
        assert (point.weights >= -1e-9).all()
        assert portfolio_performance(point.weights, mean, cov) == pytest.approx((point.ret, point.vol))


def test_the_frontier_lies_left_of_the_cloud(sample_returns):
    # No random portfolio has less volatility than the frontier at its return.
    frontier = efficient_frontier(sample_returns, n_points=25)
    frontier_returns = np.array([point.ret for point in frontier])
    frontier_vols = np.array([point.vol for point in frontier])
    cloud_returns, cloud_vols = random_portfolios(sample_returns, n=500)
    inside = (cloud_returns >= frontier_returns[0]) & (cloud_returns <= frontier_returns[-1])
    bound = np.interp(cloud_returns[inside], frontier_returns, frontier_vols)
    assert (cloud_vols[inside] >= bound - 1e-4).all()


def test_random_portfolios_are_reproducible(sample_returns):
    mean, _ = annualized_inputs(sample_returns)
    first = random_portfolios(sample_returns, n=200, seed=7)
    again = random_portfolios(sample_returns, n=200, seed=7)
    other = random_portfolios(sample_returns, n=200, seed=8)
    assert first[0].shape == first[1].shape == (200,)
    assert (first[0] == again[0]).all() and (first[1] == again[1]).all()
    assert not (first[0] == other[0]).all()
    assert (first[0] >= mean.min()).all() and (first[0] <= mean.max()).all()
    assert (first[1] > 0).all()
