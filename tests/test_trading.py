"""
Unit tests for the environment, baselines and metrics.
They use small synthetic price series, so they need no network and no PyTorch.
Run with:  pytest
"""
import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import crypto_drl_trading as t

TICKERS = ["AAA", "BBB"]
WINDOW = 5
COST = 0.001


def make_df(n_days=140, seed=0):
    """Random-walk prices pushed through the real feature pipeline."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2022-01-01", periods=n_days, freq="D")
    rows = []
    for tick, start in zip(TICKERS, [100.0, 2000.0]):
        prices = start * np.exp(np.cumsum(rng.normal(0, 0.02, n_days)))
        rows += [{"date": d, "ticker": tick, "price": p} for d, p in zip(dates, prices)]
    return t.pivot_features(t.add_features(pd.DataFrame(rows)), TICKERS)


@pytest.fixture
def df():
    return make_df()


@pytest.fixture
def env(df):
    return t.MultiAssetTradingEnv(df, TICKERS, 10_000.0, COST, WINDOW)


def test_observation_shape_and_contents(env, df):
    obs, _ = env.reset()
    assert obs.shape == env.observation_space.shape
    assert obs.shape[0] == WINDOW * len(TICKERS) * len(t.AGENT_FEATURES) + len(TICKERS) + 1
    # The window ends on the current day, so its last row is today's features.
    today = df[env.feature_cols].iloc[env.current_step].values
    n_feat = len(env.feature_cols)
    assert np.allclose(obs[(WINDOW - 1) * n_feat: WINDOW * n_feat], today)
    # Starts fully in cash.
    assert np.allclose(obs[-(len(TICKERS) + 1):], [1.0, 0.0, 0.0])


def test_features_are_scale_free(df):
    # The agent must not see raw dollar levels (asset BBB is ~2000).
    cols = [f"{f}_{tk}" for f in t.AGENT_FEATURES for tk in TICKERS]
    assert df[cols].abs().max().max() < 20


def test_staying_in_cash_keeps_value_and_costs_nothing(env):
    env.reset()
    for _ in range(10):
        _, reward, _, _, info = env.step(0)
        assert reward == pytest.approx(0.0)
    assert info["portfolio_value"] == pytest.approx(10_000.0)


def test_buying_an_asset_pays_cost_and_earns_next_day_return(env, df):
    env.reset()
    step = env.current_step
    _, reward, _, _, info = env.step(1)  # all in AAA
    p = df["price_AAA"].values
    # Cash -> asset changes two weights by 1 each, so turnover is 2.
    expected = 10_000.0 * (1 - COST * 2) * p[step + 1] / p[step]
    assert info["portfolio_value"] == pytest.approx(expected)
    assert reward == pytest.approx(np.log(p[step + 1] / p[step]))


def test_holding_the_same_asset_pays_no_further_cost(env, df):
    env.reset()
    env.step(1)
    step = env.current_step
    before = env.portfolio_value
    _, _, _, _, info = env.step(1)
    p = df["price_AAA"].values
    assert info["portfolio_value"] == pytest.approx(before * p[step + 1] / p[step])


def test_episode_ends_at_last_day(env, df):
    env.reset()
    steps, done = 0, False
    while not done:
        _, _, done, _, _ = env.step(0)
        steps += 1
    assert steps == len(df) - 1 - WINDOW


def test_buy_and_hold_matches_hand_calculation(df):
    curve = t.run_buy_and_hold(df, TICKERS, 10_000.0, 0.0, WINDOW)
    prices = df[["price_AAA", "price_BBB"]].values
    expected = 10_000.0 * np.mean(prices[-1] / prices[WINDOW])
    assert curve.iloc[0] == pytest.approx(10_000.0)
    assert curve.iloc[-1] == pytest.approx(expected)


def test_transaction_costs_reduce_baseline_returns(df):
    for run in (t.run_buy_and_hold, t.run_moving_average_strategy, t.run_momentum_strategy):
        free = run(df, TICKERS, 10_000.0, 0.0, WINDOW)
        charged = run(df, TICKERS, 10_000.0, 0.01, WINDOW)
        assert charged.iloc[-1] <= free.iloc[-1]


def test_agent_and_baselines_cover_the_same_dates(env, df):
    agent_curve = t.run_policy(env, lambda obs: 0, "cash")
    baseline = t.run_momentum_strategy(df, TICKERS, 10_000.0, COST, WINDOW)
    assert agent_curve.index.equals(baseline.index)
    assert agent_curve.iloc[0] == baseline.iloc[0] == 10_000.0


def test_env_and_simulator_agree_for_the_same_decisions(env, df):
    # "Always hold AAA" through the environment and through the baseline
    # simulator must give the same curve: same timing, same costs.
    agent_curve = t.run_policy(env, lambda obs: 1, "aaa")
    prices = df[["price_AAA", "price_BBB"]]
    sim = t.simulate_strategy(prices, lambda i, w: np.array([0.0, 1.0, 0.0]),
                              10_000.0, COST, WINDOW, "aaa")
    assert np.allclose(agent_curve.values, sim.values)


def test_metrics_on_known_curve():
    curve = pd.Series([100.0, 110.0, 99.0, 121.0])
    m = t.compute_metrics(curve, freq=365)
    assert m["cum_return"] == pytest.approx(0.21)
    assert m["max_drawdown"] == pytest.approx(-0.10)
    r = curve.pct_change().dropna()
    assert m["sharpe"] == pytest.approx(r.mean() / r.std() * np.sqrt(365))


def test_flat_curve_has_zero_sharpe():
    m = t.compute_metrics(pd.Series([100.0] * 10))
    assert m == {"cum_return": 0.0, "sharpe": 0.0, "max_drawdown": 0.0}
