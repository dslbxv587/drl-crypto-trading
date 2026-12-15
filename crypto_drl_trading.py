"""
Deep Reinforcement Learning for Cryptocurrency Trading and Portfolio Allocation

COMP 4010 (Introduction to Reinforcement Learning), Carleton University, Fall 2025.

Pipeline:
  1. Download daily prices for BTC-USD, ETH-USD and SPY and build features.
  2. Split chronologically into a training period and a held-out test period.
  3. Train a PPO agent (stable-baselines3) in a custom Gymnasium environment.
  4. Compare it on the test period with three rule-based baselines
     (buy & hold, moving-average crossover, momentum) under the same
     start date, starting capital and transaction costs.
  5. Report cumulative return, Sharpe ratio and max drawdown, over several seeds.

Author: Boxi Liu
"""

import argparse
import math
import os
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")  # write charts to files; no display needed
import matplotlib.pyplot as plt

import gymnasium as gym
from gymnasium import spaces

# yfinance and stable-baselines3 are imported inside the functions that need
# them, so the environment, baselines and metrics can be tested without them.


# ============================================================
# 1. CONFIGURATION
# ============================================================

@dataclass
class Config:
    tickers: List[str]
    start_date: str = "2018-01-01"
    end_date: str = "2024-01-01"
    initial_cash: float = 10_000.0
    transaction_cost_pct: float = 0.001  # 0.1% of traded value
    window_size: int = 30                # lookback window for observations
    train_ratio: float = 0.8             # first 80% of dates train, last 20% test
    timesteps: int = 50_000              # PPO training steps per seed
    seeds: List[int] = field(default_factory=lambda: [42, 1, 2, 3, 4])
    # Crypto trades every day, so the merged series has one row per calendar
    # day (SPY is forward-filled over weekends). Annualise with 365, not 252.
    periods_per_year: int = 365


CONFIG = Config(
    tickers=["BTC-USD", "ETH-USD", "SPY"],  # BTC, ETH, S&P 500 ETF
)

# Features the agent observes, per asset. All are scale-free so that BTC
# (tens of thousands of dollars) and SPY (hundreds) are comparable inputs.
AGENT_FEATURES = ["log_return", "ma7_rel", "ma21_rel", "vol_7", "price_z"]


# ============================================================
# 2. DATA COLLECTION & PREPROCESSING
# ============================================================

def download_data(tickers: List[str], start: str, end: str) -> pd.DataFrame:
    """
    Download daily close prices and return them in long format:
    one row per (date, ticker) with a `price` column.
    """
    import yfinance as yf

    data = yf.download(tickers, start=start, end=end, progress=False)

    # yfinance returns MultiIndex columns in recent versions
    if isinstance(data.columns, pd.MultiIndex):
        level0 = data.columns.get_level_values(0)
        data = data["Close"] if "Close" in level0 else data["Adj Close"]
    else:
        data = data["Adj Close"] if "Adj Close" in data.columns else data["Close"]

    if isinstance(data, pd.Series):
        data = data.to_frame()

    missing = [t for t in tickers if t not in data.columns or data[t].isna().all()]
    if missing:
        raise RuntimeError(f"No price data downloaded for {missing}; try again.")

    data = data.dropna(how="all")
    data = data.ffill().bfill()

    stacked = data.stack().to_frame(name="price").reset_index()
    stacked.columns = ["date", "ticker", "price"]
    return stacked


def load_or_download(cfg: Config, prices_csv: Optional[str]) -> pd.DataFrame:
    """
    Use a saved price file if one is given and exists, otherwise download and
    save it. Yahoo revises its history, so saving the exact prices used is
    what makes a reported result reproducible later.
    """
    if prices_csv and os.path.exists(prices_csv):
        print(f"Loading prices from {prices_csv}")
        return pd.read_csv(prices_csv, parse_dates=["date"])

    raw = download_data(cfg.tickers, cfg.start_date, cfg.end_date)
    if prices_csv:
        os.makedirs(os.path.dirname(prices_csv) or ".", exist_ok=True)
        raw.to_csv(prices_csv, index=False)
        print(f"Saved prices to {prices_csv}")
    return raw


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Per ticker, add:
      - log_return : daily log return
      - ma_7, ma_21: moving averages in dollars (used by the MA baseline)
      - ma7_rel, ma21_rel: price relative to each moving average (scale-free)
      - vol_7      : 7-day standard deviation of log returns
      - price_z    : z-score of price against its own trailing 60 days

    Every feature uses only past and current prices (no look-ahead).
    """
    result = []
    for _, g in df.groupby("ticker"):
        g = g.sort_values("date").copy()
        g["log_return"] = np.log(g["price"] / g["price"].shift(1))
        g["ma_7"] = g["price"].rolling(7).mean()
        g["ma_21"] = g["price"].rolling(21).mean()
        g["ma7_rel"] = g["price"] / g["ma_7"] - 1.0
        g["ma21_rel"] = g["price"] / g["ma_21"] - 1.0
        g["vol_7"] = g["log_return"].rolling(7).std()
        g["price_z"] = (g["price"] - g["price"].rolling(60).mean()) / (
            g["price"].rolling(60).std()
        )
        result.append(g)

    df_feat = pd.concat(result, ignore_index=True)
    df_feat = df_feat.dropna().reset_index(drop=True)
    return df_feat


def pivot_features(df_feat: pd.DataFrame, tickers: List[str]) -> pd.DataFrame:
    """
    One row per date, columns named `<feature>_<ticker>`.
    """
    features = ["price", "ma_7", "ma_21"] + AGENT_FEATURES
    df_pivot = df_feat.pivot(index="date", columns="ticker")[features]
    df_pivot.columns = [f"{feat}_{tick}" for feat, tick in df_pivot.columns]
    df_pivot = df_pivot.sort_index().dropna()

    cols = [f"{feat}_{t}" for feat in features for t in tickers]
    return df_pivot[cols]


def train_test_split(df: pd.DataFrame, train_ratio: float) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Chronological split: the test period is strictly after the training period.
    """
    split_idx = int(len(df) * train_ratio)
    return df.iloc[:split_idx].copy(), df.iloc[split_idx:].copy()


# ============================================================
# 3. TRADING ENVIRONMENT (GYMNASIUM)
# ============================================================

class MultiAssetTradingEnv(gym.Env):
    """
    A simple multi-asset trading environment.

    - Observation:
        The last `window_size` days of features for all assets (up to and
        including today's close), plus the current portfolio weights.
    - Action (discrete):
        0      => hold everything in cash
        1..N   => hold 100% in asset i
    - Reward:
        Log return of the portfolio over the next day, after transaction costs.
    - Episode:
        One pass through the time series.

    Timing: at step t the agent sees data up to the close of day t, trades at
    that close, and earns the price change from day t to day t+1.
    """

    metadata = {"render_modes": ["human"]}

    def __init__(
        self,
        df: pd.DataFrame,
        tickers: List[str],
        initial_cash: float = 10_000.0,
        transaction_cost_pct: float = 0.001,
        window_size: int = 30,
    ):
        super().__init__()

        self.df = df
        self.tickers = tickers
        self.n_assets = len(tickers)
        self.initial_cash = initial_cash
        self.transaction_cost_pct = transaction_cost_pct
        self.window_size = window_size

        price_cols = [f"price_{t}" for t in tickers]
        self.price_history = self.df[price_cols].values

        self.feature_cols = [f"{f}_{t}" for f in AGENT_FEATURES for t in tickers]
        self.feature_history = self.df[self.feature_cols].values
        self.n_features_per_asset = len(AGENT_FEATURES)

        # Action: 0 = all cash, 1..N = all in one asset
        self.action_space = spaces.Discrete(self.n_assets + 1)

        # Observation: window of features, flattened, plus weights [cash, assets...]
        obs_feature_dim = self.n_assets * self.n_features_per_asset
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
        Flattened window ending at (and including) the current day.
        """
        end = self.current_step + 1
        start = end - self.window_size
        feature_flat = self.feature_history[start:end, :].reshape(-1)
        return np.concatenate([feature_flat, self.weights], axis=0).astype(np.float32)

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
    return MultiAssetTradingEnv(
        df=df,
        tickers=tickers,
        initial_cash=cfg.initial_cash,
        transaction_cost_pct=cfg.transaction_cost_pct,
        window_size=cfg.window_size,
    )


# ============================================================
# 4. BASELINE STRATEGIES
# ============================================================
#
# Every baseline goes through `simulate_strategy`, which uses the same rules
# as the environment: decide at the close of day t, pay the transaction cost
# on the weights that change, earn the price change from t to t+1. All curves
# start on the same day (index `start`) with the same cash, so they are
# directly comparable with the agent's curve.

def simulate_strategy(
    prices: pd.DataFrame,
    choose_weights: Callable[[int, np.ndarray], np.ndarray],
    initial_cash: float,
    transaction_cost_pct: float,
    start: int,
    name: str,
) -> pd.Series:
    """
    prices: one column per asset.
    choose_weights(i, current_weights) -> target weights [cash, asset1, ...]
    Returns the portfolio value at each close from `start` to the last day.
    """
    p = prices.values
    n_assets = p.shape[1]
    weights = np.zeros(n_assets + 1)
    weights[0] = 1.0
    value = initial_cash
    values = [value]

    for i in range(start, len(p) - 1):
        target = choose_weights(i, weights)
        turnover = np.abs(target - weights).sum()
        value -= value * transaction_cost_pct * turnover

        relatives = p[i + 1] / p[i]
        growth = target[0] + np.dot(target[1:], relatives)
        value *= growth

        # Weights drift with prices until the next decision
        weights = np.concatenate([[target[0]], target[1:] * relatives]) / growth
        values.append(value)

    return pd.Series(values, index=prices.index[start:], name=name)


def run_buy_and_hold(df, tickers, initial_cash, transaction_cost_pct=0.0, start=0) -> pd.Series:
    """
    Buy equal dollar amounts of every asset on the first day and never trade again.
    """
    prices = df[[f"price_{t}" for t in tickers]]
    n = len(tickers)
    equal = np.concatenate([[0.0], np.full(n, 1.0 / n)])

    def choose(i, current):
        return equal if i == start else current  # buy once, then hold

    return simulate_strategy(prices, choose, initial_cash, transaction_cost_pct, start, "BuyHold")


def run_moving_average_strategy(df, tickers, initial_cash, transaction_cost_pct=0.0, start=0) -> pd.Series:
    """
    Moving-average crossover: an asset is 'long' while its 7-day average is
    above its 21-day average. Split capital equally across long assets; hold
    cash if none are long.
    """
    prices = df[[f"price_{t}" for t in tickers]]
    ma7 = df[[f"ma_7_{t}" for t in tickers]].values
    ma21 = df[[f"ma_21_{t}" for t in tickers]].values

    def choose(i, current):
        longs = ma7[i] > ma21[i]
        target = np.zeros(len(tickers) + 1)
        if longs.any():
            target[1:] = longs / longs.sum()
        else:
            target[0] = 1.0
        return target

    return simulate_strategy(prices, choose, initial_cash, transaction_cost_pct, start, "MA_Crossover")


def run_momentum_strategy(df, tickers, initial_cash, transaction_cost_pct=0.0, start=0, lookback: int = 20) -> pd.Series:
    """
    Momentum: each day hold the single asset with the highest positive
    `lookback`-day return; hold cash if all are negative or there is not yet
    enough history.
    """
    prices = df[[f"price_{t}" for t in tickers]]
    momentum = prices.pct_change(lookback).values

    def choose(i, current):
        target = np.zeros(len(tickers) + 1)
        mom = momentum[i]
        if np.isnan(mom).any() or mom.max() <= 0:
            target[0] = 1.0
        else:
            target[1 + int(np.argmax(mom))] = 1.0
        return target

    return simulate_strategy(prices, choose, initial_cash, transaction_cost_pct, start, "Momentum")


# ============================================================
# 5. EVALUATION METRICS
# ============================================================

def compute_metrics(equity_curve: pd.Series, freq: int = 365) -> Dict[str, float]:
    """
    - cum_return  : end value / start value - 1
    - sharpe      : annualised mean / std of daily returns (risk-free rate 0)
    - max_drawdown: largest peak-to-trough decline (a negative number)
    freq: rows per year (365 for calendar-daily data, 252 for trading days)
    """
    equity = equity_curve.dropna()
    returns = equity.pct_change().dropna()
    if len(returns) == 0:
        return {"cum_return": 0.0, "sharpe": 0.0, "max_drawdown": 0.0}

    cum_return = equity.iloc[-1] / equity.iloc[0] - 1.0

    std_ret = returns.std()
    sharpe = 0.0 if std_ret == 0 else returns.mean() / std_ret * np.sqrt(freq)

    running_max = equity.cummax()
    max_drawdown = ((equity - running_max) / running_max).min()

    return {
        "cum_return": float(cum_return),
        "sharpe": float(sharpe),
        "max_drawdown": float(max_drawdown),
    }


def plot_equity_curves(baselines: Dict[str, pd.Series], ppo_curves: Dict[int, pd.Series], save_path: str):
    plt.figure(figsize=(10, 6))
    for name, curve in baselines.items():
        plt.plot(curve.index, curve.values, label=name)
    for seed, curve in ppo_curves.items():
        plt.plot(curve.index, curve.values, color="tab:red", alpha=0.25, linewidth=1)
    if ppo_curves:
        mean_curve = pd.concat(ppo_curves.values(), axis=1).mean(axis=1)
        plt.plot(mean_curve.index, mean_curve.values, color="tab:red",
                 linewidth=2, label=f"PPO (mean of {len(ppo_curves)} seeds)")
    plt.title("Test period: baselines vs PPO agent")
    plt.xlabel("Date")
    plt.ylabel("Portfolio value ($)")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()
    print(f"Chart saved to {save_path}")


# ============================================================
# 6. DRL (PPO) TRAINING
# ============================================================

def train_ppo(env: gym.Env, timesteps: int = 50_000, seed: int = 42, verbose: int = 0):
    """
    Train a PPO agent (MLP policy, stable-baselines3 defaults) on `env`.
    """
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv

    vec_env = DummyVecEnv([lambda: env])
    model = PPO("MlpPolicy", vec_env, verbose=verbose, seed=seed)
    model.learn(total_timesteps=timesteps)
    return model


def run_policy(env: MultiAssetTradingEnv, policy: Callable[[np.ndarray], int], name: str) -> pd.Series:
    """
    Run `policy(observation) -> action` through one episode and return the
    portfolio value at each close, starting with the initial cash.
    """
    obs, _ = env.reset()
    values = [env.portfolio_value]
    terminated = truncated = False

    while not (terminated or truncated):
        obs, _, terminated, truncated, info = env.step(int(policy(obs)))
        values.append(info["portfolio_value"])

    dates = env.df.index[env.window_size: env.window_size + len(values)]
    return pd.Series(values[: len(dates)], index=dates, name=name)


def run_trained_agent(env: MultiAssetTradingEnv, model) -> pd.Series:
    return run_policy(env, lambda obs: model.predict(obs, deterministic=True)[0], "PPO_Agent")


# ============================================================
# 7. MAIN EXECUTION PIPELINE
# ============================================================

def run_baselines(test_df: pd.DataFrame, cfg: Config) -> Dict[str, pd.Series]:
    args = (test_df, cfg.tickers, cfg.initial_cash, cfg.transaction_cost_pct, cfg.window_size)
    return {
        "Buy & Hold": run_buy_and_hold(*args),
        "MA Crossover": run_moving_average_strategy(*args),
        "Momentum": run_momentum_strategy(*args),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0].strip())
    parser.add_argument("--timesteps", type=int, default=CONFIG.timesteps,
                        help="PPO training steps per seed")
    parser.add_argument("--seeds", type=int, nargs="+", default=CONFIG.seeds,
                        help="random seeds to train and evaluate")
    parser.add_argument("--prices-csv", default="data/prices.csv",
                        help="price file to load, or to create on first run")
    parser.add_argument("--out-dir", default="results", help="where to write outputs")
    args = parser.parse_args()

    cfg = CONFIG
    cfg.timesteps, cfg.seeds = args.timesteps, args.seeds
    os.makedirs(args.out_dir, exist_ok=True)

    raw = load_or_download(cfg, args.prices_csv)
    df_all = pivot_features(add_features(raw), cfg.tickers)
    train_df, test_df = train_test_split(df_all, cfg.train_ratio)

    eval_dates = test_df.index[cfg.window_size:]
    print(f"Train: {train_df.index[0].date()} to {train_df.index[-1].date()} ({len(train_df)} days)")
    print(f"Test : {eval_dates[0].date()} to {eval_dates[-1].date()} ({len(eval_dates)} days, "
          f"after a {cfg.window_size}-day warm-up)")

    rows = []

    # --- Baselines on the test period --- #
    baseline_curves = run_baselines(test_df, cfg)
    for name, curve in baseline_curves.items():
        rows.append({"strategy": name, "seed": "", **compute_metrics(curve, cfg.periods_per_year)})

    # --- PPO: train on the training period, evaluate on the test period --- #
    ppo_curves = {}
    for seed in cfg.seeds:
        print(f"Training PPO, seed {seed}, {cfg.timesteps} steps...")
        model = train_ppo(make_env(train_df, cfg.tickers, cfg), cfg.timesteps, seed)
        curve = run_trained_agent(make_env(test_df, cfg.tickers, cfg), model)
        ppo_curves[seed] = curve
        rows.append({"strategy": "PPO", "seed": seed, **compute_metrics(curve, cfg.periods_per_year)})

    results = pd.DataFrame(rows)
    results.to_csv(os.path.join(args.out_dir, "results.csv"), index=False)

    # --- Summary --- #
    print(f"\n{'Strategy':<22}{'Return':>10}{'Sharpe':>10}{'Max DD':>10}")
    print("-" * 52)
    for _, r in results[results["strategy"] != "PPO"].iterrows():
        print(f"{r['strategy']:<22}{r['cum_return']*100:>9.2f}%{r['sharpe']:>10.2f}{r['max_drawdown']*100:>9.2f}%")
    ppo = results[results["strategy"] == "PPO"]
    for _, r in ppo.iterrows():
        print(f"{'PPO seed ' + str(r['seed']):<22}{r['cum_return']*100:>9.2f}%{r['sharpe']:>10.2f}{r['max_drawdown']*100:>9.2f}%")
    if len(ppo) > 1:
        m, s = ppo[["cum_return", "sharpe", "max_drawdown"]].mean(), ppo[["cum_return", "sharpe", "max_drawdown"]].std()
        print("-" * 52)
        print(f"{'PPO mean':<22}{m['cum_return']*100:>9.2f}%{m['sharpe']:>10.2f}{m['max_drawdown']*100:>9.2f}%")
        print(f"{'PPO std':<22}{s['cum_return']*100:>9.2f}%{s['sharpe']:>10.2f}{s['max_drawdown']*100:>9.2f}%")

    plot_equity_curves(baseline_curves, ppo_curves, os.path.join(args.out_dir, "equity_curves.png"))
    print(f"Metrics saved to {os.path.join(args.out_dir, 'results.csv')}")


if __name__ == "__main__":
    main()
