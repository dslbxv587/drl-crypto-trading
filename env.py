import gymnasium as gym
from gymnasium import spaces
import numpy as np
import pandas as pd
import yfinance as yf

class MultiAssetTradingEnv(gym.Env):
    """
    Multi-Asset Trading Environment for Reinforcement Learning
    -----------------------------------------------------------
    Supports multiple assets (e.g., BTC, ETH, SPY)
    Observation: price history, technical features, positions, and balance
    Action: vector of continuous weights (-1 to 1) for each asset
    Reward: change in portfolio value (profit/loss)
    """

    metadata = {"render_modes": ["human"]}

    def __init__(self, tickers=["BTC-USD", "ETH-USD"], window_size=10, initial_balance=10000):
        super(MultiAssetTradingEnv, self).__init__()

        self.tickers = tickers
        self.window_size = window_size
        self.initial_balance = initial_balance

        # Fetch price data from Yahoo Finance
        self.df = self._load_data()
        self.n_steps = len(self.df)
        self.n_assets = len(self.tickers)

        # Observation: price history for each asset + position + balance
        obs_shape = (self.n_assets * window_size + self.n_assets + 1,)
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=obs_shape, dtype=np.float32)

        # Actions: continuous position weights for each asset (-1 = short, 1 = long)
        self.action_space = spaces.Box(low=-1, high=1, shape=(self.n_assets,), dtype=np.float32)

        self.reset()

    def _load_data(self):
        data = {}
        for t in self.tickers:
            df = yf.download(t, start="2023-01-01", end="2025-01-01", progress=False)
            data[t] = df["Close"].values
        df = pd.DataFrame(data)
        df = df.fillna(method="ffill")
        return df

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.balance = self.initial_balance
        self.positions = np.zeros(self.n_assets)
        self.current_step = self.window_size
        self.net_worth = self.initial_balance
        self.trades = []

        obs = self._get_observation()
        return obs, {}

    def _get_observation(self):
        price_history = self.df.iloc[self.current_step - self.window_size:self.current_step].values.flatten()
        obs = np.concatenate((price_history, self.positions, [self.balance]))
        return obs.astype(np.float32)

    def step(self, action):
        done = False
        truncated = False

        current_prices = self.df.iloc[self.current_step].values
        prev_worth = self.net_worth

        # Apply action as target position weights
        weights = np.tanh(action)  # Ensure bounded between -1 and 1
        portfolio_value = self.balance + np.sum(self.positions * current_prices)

        # Adjust holdings
        target_values = weights * portfolio_value
        delta = target_values - (self.positions * current_prices)
        self.balance -= np.sum(np.abs(delta) * 0.001)  # trading cost (0.1%)
        self.positions = target_values / current_prices

        # Update net worth
        self.net_worth = self.balance + np.sum(self.positions * current_prices)
        reward = self.net_worth - prev_worth

        # Advance one time step
        self.current_step += 1
        if self.current_step >= self.n_steps - 1:
            done = True

        obs = self._get_observation()
        info = {"net_worth": self.net_worth, "balance": self.balance}
        return obs, reward, done, truncated, info

    def render(self):
        print(f"Step: {self.current_step} | Net Worth: {self.net_worth:.2f} | Balance: {self.balance:.2f}")
