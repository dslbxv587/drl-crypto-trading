"""
Deep Reinforcement Learning for Cryptocurrency Trading and Portfolio Optimization

This script implements:
- Data collection and preprocessing (BTC, ETH, SPY as example assets)
- A custom Gym trading environment for multi-asset portfolio allocation
- Baseline strategies: Buy & Hold, Moving Average, Momentum
- A DRL agent using PPO (from stable-baselines3)
- Evaluation metrics: cumulative returns, Sharpe ratio, max drawdown

Author: Boxi Liu 
"""

import os
import math
import datetime as dt
from dataclasses import dataclass
from typing import List, Tuple, Dict, Optional

import numpy as np
import pandas as pd
import yfinance as yf
import matplotlib.pyplot as plt

import gymnasium as gym
from gymnasium import spaces

from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv


# ============================================================
# 1. CONFIGURATION
# ============================================================

@dataclass
class Config:
    tickers: List[str]
    start_date: str = "2018-01-01"
    end_date: str = "2024-01-01"
    initial_cash: float = 10_000.0
    transaction_cost_pct: float = 0.001  # 0.1% per trade
    window_size: int = 30               # lookback window for observations
    train_ratio: float = 0.8            # 80% data for training, 20% for test
    random_seed: int = 42


CONFIG = Config(
    tickers=["BTC-USD", "ETH-USD", "SPY"],  # BTC, ETH, S&P500 ETF
)


# ============================================================
# 2. DATA COLLECTION & PREPROCESSING
# ============================================================

def download_data(tickers: List[str], start: str, end: str) -> pd.DataFrame:
    """
    Download adjusted close prices for given tickers between start and end dates.
    Returns a DataFrame with MultiIndex (date, ticker).
    """
    data = yf.download(tickers, start=start, end=end, progress=False)
    
    # Handle different yfinance output formats
    # Try to get the Close column (new format: MultiIndex columns)
    if isinstance(data.columns, pd.MultiIndex):
        if 'Close' in data.columns.get_level_values(0):
            data = data['Close']
        else:
            # Try Adj Close for older yfinance versions
            data = data['Adj Close']
    else:
        # Single-level columns, try Adj Close
        if "Adj Close" in data.columns:
            data = data["Adj Close"]
        else:
            data = data["Close"]
    
    if isinstance(data, pd.Series):
        data = data.to_frame()

    data = data.dropna(how="all")
    data = data.ffill().bfill()

    # Stack to multi-index format: (date, ticker) rows
    stacked = data.stack().to_frame(name="price").reset_index()
    stacked.columns = ["date", "ticker", "price"]

    return stacked


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add simple features for each ticker:
      - daily log return
      - 7-day and 21-day moving average
      - 7-day volatility (std of log returns)
      - normalized price (z-score per asset)
    """
    df = df.copy()
    df["log_return"] = 0.0
    df["ma_7"] = 0.0
    df["ma_21"] = 0.0
    df["vol_7"] = 0.0
    df["price_z"] = 0.0

    result = []
    for ticker, g in df.groupby("ticker"):
        g = g.sort_values("date").copy()
        g["log_return"] = np.log(g["price"] / g["price"].shift(1))
        g["ma_7"] = g["price"].rolling(7).mean()
        g["ma_21"] = g["price"].rolling(21).mean()
        g["vol_7"] = g["log_return"].rolling(7).std()

        # Normalize price per asset (z-score)
        g["price_z"] = (g["price"] - g["price"].rolling(60).mean()) / (
            g["price"].rolling(60).std()
        )

        result.append(g)

    df_feat = pd.concat(result, ignore_index=True)
    df_feat = df_feat.dropna().reset_index(drop=True)
    return df_feat


def pivot_features(df_feat: pd.DataFrame, tickers: List[str]) -> pd.DataFrame:
    """
    Pivot the features to have one row per date, with columns per ticker and feature.
    """
    features = ["price", "log_return", "ma_7", "ma_21", "vol_7", "price_z"]
    df_pivot = df_feat.pivot(index="date", columns="ticker")[features]

    # Flatten MultiIndex columns: (feature, ticker) -> feature_ticker
    df_pivot.columns = ["{}_{}".format(feat, tick) for feat, tick in df_pivot.columns]
    df_pivot = df_pivot.sort_index()
    df_pivot = df_pivot.dropna()

    # Ensure only required tickers are present
    expected_cols = []
    for feat in features:
        for t in tickers:
            expected_cols.append(f"{feat}_{t}")
    # Keep intersection
    cols_to_keep = [c for c in expected_cols if c in df_pivot.columns]
    df_pivot = df_pivot[cols_to_keep]

    return df_pivot


def train_test_split(df: pd.DataFrame, train_ratio: float) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Split the time series by date into train / test sets.
    """
    n = len(df)
    split_idx = int(n * train_ratio)
    train = df.iloc[:split_idx].copy()
    test = df.iloc[split_idx:].copy()
    return train, test


# ============================================================
# 3. TRADING ENVIRONMENT (GYM)
# ============================================================

class MultiAssetTradingEnv(gym.Env):
    """
    A simple multi-asset trading environment.

    - Observation:
        Last `window_size` days of feature vectors for all assets,
        plus current portfolio weights and cash fraction.
    - Action space:
        Discrete: choose portfolio allocation among (num_assets + 1) discrete choices.
        0 => stay in cash (no exposure)
        1..N => invest 100% in that asset.

      (You can later extend to continuous weights.)

    - Reward:
        Change in portfolio value (log or simple return) at each step.

    - Episode:
        One pass through the time series.
    """

    metadata = {"render.modes": ["human"]}

    def __init__(
        self,
        df: pd.DataFrame,
        tickers: List[str],
        initial_cash: float = 10_000.0,
        transaction_cost_pct: float = 0.001,
        window_size: int = 30,
    ):
        super(MultiAssetTradingEnv, self).__init__()

        self.df = df
        self.tickers = tickers
        self.n_assets = len(tickers)
        self.initial_cash = initial_cash
        self.transaction_cost_pct = transaction_cost_pct
        self.window_size = window_size

        # --- Build price matrix and feature matrix --- #
        price_cols = [f"price_{t}" for t in tickers]
        self.price_history = self.df[price_cols].values

        # features = all columns that are not price_*
        self.feature_cols = [c for c in self.df.columns if not c.startswith("price_")]
        self.feature_history = self.df[self.feature_cols].values

        self.n_features_per_asset = len(self.feature_cols) // self.n_assets

        # --- Spaces --- #
        # Action: 0 = all cash, 1..N choose single asset (100%)
        self.action_space = spaces.Discrete(self.n_assets + 1)

        # Observation size:
        # window_size * (features per asset * n_assets)  + (portfolio weights (n_assets+1))
        obs_feature_dim = self.n_assets * self.n_features_per_asset
        self.obs_shape = (self.window_size, obs_feature_dim)
        self.flat_obs_dim = self.window_size * obs_feature_dim + (self.n_assets + 1)

        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(self.flat_obs_dim,), dtype=np.float32
        )

        # Internal state
        self.current_step: int = 0
        self.portfolio_value: float = self.initial_cash
        # Portfolio weights: [w_cash, w_asset1, ..., w_assetN], sum to 1
        self.weights: np.ndarray = np.zeros(self.n_assets + 1)
        self.weights[0] = 1.0  # all cash
        self.last_portfolio_value: float = self.portfolio_value

    def _get_observation(self) -> np.ndarray:
        """
        Build flattened observation vector.
        """
        start = self.current_step - self.window_size
        end = self.current_step

        # Feature window
        feature_window = self.feature_history[start:end, :]
        # Flatten
        feature_flat = feature_window.reshape(-1)

        obs = np.concatenate([feature_flat, self.weights], axis=0).astype(np.float32)
        return obs

    def reset(self, seed=None, options=None):
        """
        Reset environment state at the beginning of an episode.
        """
        super().reset(seed=seed)
        # Start at index window_size (we need window_size days as history)
        self.current_step = self.window_size
        self.portfolio_value = self.initial_cash
        self.last_portfolio_value = self.initial_cash
        self.weights = np.zeros(self.n_assets + 1)
        self.weights[0] = 1.0  # all cash

        return self._get_observation(), {}

    def step(self, action: int):
        """
        Take an action:
        - Adjust portfolio weights (all-in on selected asset or cash)
        - Compute reward as change in portfolio value
        - Advance one time step
        """
        terminated = False
        truncated = False

        # --- 1. Compute new target weights from action --- #
        target_weights = np.zeros(self.n_assets + 1)
        if action == 0:
            # All cash
            target_weights[0] = 1.0
        else:
            # All in selected asset
            target_weights[action] = 1.0

        # --- 2. Apply transaction cost on weight change --- #
        weight_change = np.abs(target_weights - self.weights)
        turnover = weight_change.sum()
        transaction_cost = self.portfolio_value * self.transaction_cost_pct * turnover

        # Deduct transaction costs immediately
        self.portfolio_value -= transaction_cost
        if self.portfolio_value <= 0:
            # Bankrupt
            self.portfolio_value = 0.0
            terminated = True
            reward = -1.0
            obs = self._get_observation()
            info = {"portfolio_value": self.portfolio_value}
            return obs, reward, terminated, truncated, info

        self.weights = target_weights

        # --- 3. Price relatives for the next step --- #
        # Price change from t to t+1
        if self.current_step >= len(self.price_history) - 1:
            terminated = True
            obs = self._get_observation()
            reward = 0.0
            info = {"portfolio_value": self.portfolio_value}
            return obs, reward, terminated, truncated, info

        current_prices = self.price_history[self.current_step, :]  # at time t
        next_prices = self.price_history[self.current_step + 1, :]  # at time t+1
        price_relatives = next_prices / current_prices  # shape: (n_assets,)

        # Portfolio return: w_cash * 1 + sum(w_i * price_relative_i)
        # weights[0] is cash, which has relative 1
        portfolio_return = self.weights[0] * 1.0 + np.dot(
            self.weights[1:], price_relatives
        )

        # --- 4. Update portfolio value & compute reward --- #
        self.last_portfolio_value = self.portfolio_value
        self.portfolio_value *= portfolio_return

        # Reward: log return of portfolio
        if self.portfolio_value <= 0:
            reward = -1.0
            terminated = True
        else:
            reward = math.log(self.portfolio_value / self.last_portfolio_value)

        # Advance time index
        self.current_step += 1
        if self.current_step >= len(self.price_history) - 1:
            terminated = True

        obs = self._get_observation()
        info = {"portfolio_value": self.portfolio_value}

        return obs, reward, terminated, truncated, info

    def render(self, mode="human"):
        print(f"Step: {self.current_step}, Portfolio Value: {self.portfolio_value:.2f}, Weights: {self.weights}")


def make_env(df: pd.DataFrame, tickers: List[str], cfg: Config) -> gym.Env:
    """
    Helper to create the environment.
    """
    env = MultiAssetTradingEnv(
        df=df,
        tickers=tickers,
        initial_cash=cfg.initial_cash,
        transaction_cost_pct=cfg.transaction_cost_pct,
        window_size=cfg.window_size,
    )
    return env


# ============================================================
# 4. BASELINE STRATEGIES
# ============================================================

def run_buy_and_hold(df: pd.DataFrame, tickers: List[str], initial_cash: float) -> pd.Series:
    """
    Buy & Hold baseline:
    - At the first date, invest equal capital in each asset.
    - Hold until the end.
    Returns equity curve (Series of portfolio value).
    """
    price_cols = [f"price_{t}" for t in tickers]
    prices = df[price_cols]
    prices = prices.dropna()

    # Initial allocation: equal cash per asset
    n_assets = len(tickers)
    capital_per_asset = initial_cash / n_assets
    # Number of units per asset (bought at first day price)
    first_prices = prices.iloc[0]
    units = capital_per_asset / first_prices

    equity_curve = (prices * units.values).sum(axis=1)
    equity_curve.name = "BuyHold"
    return equity_curve


def run_moving_average_strategy(df: pd.DataFrame, tickers: List[str], initial_cash: float) -> pd.Series:
    """
    Moving Average crossover baseline (very simple):
    - For each asset:
        if MA_7 > MA_21 -> we are long
        else -> flat.
    - Allocate equal capital to all assets that are 'long'.
    - If no asset is long, stay in cash.
    """
    price_cols = [f"price_{t}" for t in tickers]
    ma7_cols = [f"ma_7_{t}" for t in tickers]
    ma21_cols = [f"ma_21_{t}" for t in tickers]

    prices = df[price_cols].dropna()
    ma7 = df[ma7_cols].loc[prices.index]
    ma21 = df[ma21_cols].loc[prices.index]

    equity = initial_cash
    equity_curve = []

    # Start with all cash
    holdings = np.zeros(len(tickers))

    for i in range(len(prices)):
        if i == 0:
            equity_curve.append(equity)
            continue

        # Update equity value based on previous holdings and price changes
        prev_prices = prices.iloc[i - 1].values
        curr_prices = prices.iloc[i].values
        if holdings.sum() > 0:
            equity = (holdings * curr_prices).sum()

        # Determine signals
        longs = ma7.iloc[i].values > ma21.iloc[i].values
        n_longs = longs.sum()

        if n_longs > 0:
            capital_per_asset = equity / n_longs
            holdings = np.where(longs, capital_per_asset / curr_prices, 0.0)
        else:
            # all cash
            holdings = np.zeros(len(tickers))

        equity_curve.append(equity)

    equity_series = pd.Series(equity_curve, index=prices.index, name="MA_Crossover")
    return equity_series


def run_momentum_strategy(df: pd.DataFrame, tickers: List[str], initial_cash: float, lookback: int = 20) -> pd.Series:
    """
    Momentum baseline:
    - Each day, compute lookback return for each asset.
    - Invest fully in the asset with highest positive momentum; if all negative, stay in cash.
    """
    price_cols = [f"price_{t}" for t in tickers]
    prices = df[price_cols].dropna()

    momentum = prices.pct_change(lookback)
    equity = initial_cash
    equity_curve = []
    holdings = np.zeros(len(tickers))

    for i in range(len(prices)):
        if i == 0:
            equity_curve.append(equity)
            continue

        # Update equity based on previous holdings
        prev_prices = prices.iloc[i - 1].values
        curr_prices = prices.iloc[i].values
        if holdings.sum() > 0:
            equity = (holdings * curr_prices).sum()

        # Compute momentum
        if i <= lookback:
            equity_curve.append(equity)
            continue

        mom = momentum.iloc[i].values
        best_idx = np.argmax(mom)
        if mom[best_idx] > 0:
            # Invest all equity in best asset
            holdings = np.zeros(len(tickers))
            holdings[best_idx] = equity / curr_prices[best_idx]
        else:
            # Stay in cash
            holdings = np.zeros(len(tickers))

        equity_curve.append(equity)

    equity_series = pd.Series(equity_curve, index=prices.index, name="Momentum")
    return equity_series


# ============================================================
# 5. EVALUATION METRICS
# ============================================================

def compute_metrics(equity_curve: pd.Series, freq: int = 252) -> Dict[str, float]:
    """
    Compute:
    - Cumulative return
    - Annualized Sharpe ratio (risk-free assumed 0)
    - Max drawdown
    freq: number of trading periods per year (252 for daily)
    """
    equity = equity_curve.dropna()
    returns = equity.pct_change().dropna()
    if len(returns) == 0:
        return {"cum_return": 0.0, "sharpe": 0.0, "max_drawdown": 0.0}

    cum_return = equity.iloc[-1] / equity.iloc[0] - 1.0

    mean_ret = returns.mean()
    std_ret = returns.std()
    if std_ret == 0:
        sharpe = 0.0
    else:
        sharpe = (mean_ret * freq) / (std_ret * np.sqrt(freq))

    # Max drawdown
    running_max = equity.cummax()
    drawdown = (equity - running_max) / running_max
    max_drawdown = drawdown.min()

    return {
        "cum_return": float(cum_return),
        "sharpe": float(sharpe),
        "max_drawdown": float(max_drawdown),
    }


def plot_equity_curves(curves: Dict[str, pd.Series], title: str = "Equity Curves", save_path: Optional[str] = None):
    plt.figure(figsize=(10, 6))
    for name, curve in curves.items():
        plt.plot(curve.index, curve.values, label=name)
    plt.title(title)
    plt.xlabel("Date")
    plt.ylabel("Portfolio Value")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path)
        print(f"Chart saved to {save_path}")
    else:
        plt.show()


# ============================================================
# 6. DRL (PPO) TRAINING
# ============================================================

def train_ppo(env: gym.Env, timesteps: int = 50_000, seed: int = 42) -> PPO:
    """
    Train PPO agent on given environment.
    """
    np.random.seed(seed)

    vec_env = DummyVecEnv([lambda: env])
    model = PPO(
        "MlpPolicy",
        vec_env,
        verbose=1,
        seed=seed,
        tensorboard_log=None,
    )
    model.learn(total_timesteps=timesteps)
    return model


def run_trained_agent(env: gym.Env, model: PPO) -> pd.Series:
    """
    Run trained agent on environment and collect equity curve over time.
    """
    obs, info = env.reset()
    terminated = False
    truncated = False
    equity_values = []
    dates = env.df.index[env.window_size:]  # roughly align with env steps

    while not (terminated or truncated):
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(int(action))
        equity_values.append(info["portfolio_value"])

        if len(equity_values) >= len(dates):
            break

    equity_series = pd.Series(equity_values, index=dates[: len(equity_values)], name="PPO_Agent")
    return equity_series


# ============================================================
# 7. MAIN EXECUTION PIPELINE
# ============================================================

def main():
    cfg = CONFIG
    np.random.seed(cfg.random_seed)

    print("Downloading data...")
    raw = download_data(cfg.tickers, cfg.start_date, cfg.end_date)
    print(f"Raw data shape: {raw.shape}")

    print("Adding features...")
    feat = add_features(raw)

    print("Pivoting features...")
    df_all = pivot_features(feat, cfg.tickers)
    print(f"Feature DataFrame shape: {df_all.shape}")

    # Train / Test split
    train_df, test_df = train_test_split(df_all, cfg.train_ratio)

    print(f"Train shape: {train_df.shape}, Test shape: {test_df.shape}")

    # --- Baselines on Test Set (using only test_df portion) --- #
    print("\nRunning baselines on test set...")
    bh_curve = run_buy_and_hold(test_df, cfg.tickers, cfg.initial_cash)
    ma_curve = run_moving_average_strategy(test_df, cfg.tickers, cfg.initial_cash)
    mom_curve = run_momentum_strategy(test_df, cfg.tickers, cfg.initial_cash)

    print("\n" + "="*70)
    print("BASELINE STRATEGIES METRICS")
    print("="*70)
    baseline_results = {}
    for name, curve in [("Buy & Hold", bh_curve), ("MA Crossover", ma_curve), ("Momentum", mom_curve)]:
        metrics = compute_metrics(curve)
        baseline_results[name] = metrics
        print(f"\n{name}:")
        print(f"  Cumulative Return: {metrics['cum_return']*100:.2f}%")
        print(f"  Sharpe Ratio: {metrics['sharpe']:.4f}")
        print(f"  Max Drawdown: {metrics['max_drawdown']*100:.2f}%")

    # --- RL Training on Training Set --- #
    print("\n" + "="*70)
    print("PPO AGENT TRAINING")
    print("="*70)
    print("\nCreating training environment...")
    env_train = make_env(train_df, cfg.tickers, cfg)

    print("Training PPO agent (timesteps=50_000)...")
    model = train_ppo(env_train, timesteps=50_000, seed=cfg.random_seed)

    # --- Evaluate RL Agent on Test Environment --- #
    print("\n" + "="*70)
    print("PPO AGENT EVALUATION")
    print("="*70)
    print("\nCreating test environment...")
    env_test = make_env(test_df, cfg.tickers, cfg)

    print("Evaluating trained PPO agent on test environment...")
    ppo_curve = run_trained_agent(env_test, model)

    ppo_metrics = compute_metrics(ppo_curve)
    print(f"\nPPO Agent:")
    print(f"  Cumulative Return: {ppo_metrics['cum_return']*100:.2f}%")
    print(f"  Sharpe Ratio: {ppo_metrics['sharpe']:.4f}")
    print(f"  Max Drawdown: {ppo_metrics['max_drawdown']*100:.2f}%")

    # --- Summary Table --- #
    print("\n" + "="*70)
    print("COMPARATIVE RESULTS SUMMARY")
    print("="*70)
    print(f"\n{'Strategy':<20} {'Return':<15} {'Sharpe Ratio':<15} {'Max Drawdown':<15}")
    print("-" * 70)
    
    all_results = {**baseline_results, "PPO Agent": ppo_metrics}
    for name, metrics in all_results.items():
        ret_str = f"{metrics['cum_return']*100:>6.2f}%"
        sharpe_str = f"{metrics['sharpe']:>6.4f}"
        dd_str = f"{metrics['max_drawdown']*100:>6.2f}%"
        print(f"{name:<20} {ret_str:<15} {sharpe_str:<15} {dd_str:<15}")
    
    # --- Plot all equity curves --- #
    print("\nGenerating equity curves graph...")
    curves = {
        "Buy & Hold": bh_curve,
        "MA Crossover": ma_curve,
        "Momentum": mom_curve,
        "PPO Agent": ppo_curve,
    }
    plot_equity_curves(curves, title="Baseline vs PPO Agent Equity Curves", save_path="equity_curves.png")
    
    print("\n" + "="*70)
    print("Demo Complete!")
    print("="*70)


if __name__ == "__main__":
    main()
