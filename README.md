# Deep Reinforcement Learning for Crypto and Equity Allocation

A PPO agent that decides each day whether to hold Bitcoin, Ethereum, the S&P 500 ETF (SPY) or cash, compared against three rule-based strategies on a held-out test period.

Individual final project for COMP 4010 (Introduction to Reinforcement Learning), Carleton University, Fall 2025.

## What it does

1. Downloads daily closing prices for BTC-USD, ETH-USD and SPY from 2018 to 2023 (yfinance) and saves them, so a result can be reproduced from the exact same data.
2. Builds five scale-free features per asset: daily log return, price relative to its 7-day and 21-day moving averages, 7-day volatility, and a 60-day price z-score.
3. Splits the dates chronologically: the first 80% for training, the last 20% for testing.
4. Trains a PPO agent (Stable-Baselines3, MLP policy) in a custom Gymnasium environment, once per random seed.
5. Evaluates the agent and three baselines on the test period and reports cumulative return, annualised Sharpe ratio and maximum drawdown.

## The environment

| | |
|---|---|
| Observation | The last 30 days of features for all three assets, plus current portfolio weights (454 numbers) |
| Actions | 4 discrete choices: all cash, all BTC, all ETH, all SPY |
| Reward | Log return of the portfolio over the next day, after transaction costs |
| Costs | 0.1% of the value traded |
| Timing | The agent sees data up to today's close, trades at that close, and earns the change to tomorrow's close |

## Baselines

- **Buy & Hold**: equal dollars in each asset on day one, never rebalanced.
- **MA Crossover**: hold each asset while its 7-day average is above its 21-day average, split equally; cash if none qualify.
- **Momentum**: hold the single asset with the best positive 20-day return; cash if all are negative.

All four strategies start on the same day with the same cash and pay the same transaction costs, and they share the same timing rules. A unit test checks that the environment and the baseline simulator produce identical curves for identical decisions.

## Running it

```bash
pip install -r requirements.txt
python crypto_drl_trading.py            # 5 seeds x 50,000 steps
python crypto_drl_trading.py --seeds 42 --timesteps 20000   # quicker
pytest                                   # unit tests (no network or PyTorch needed)
```

The first run downloads prices to `data/prices.csv`; later runs reuse that file. Outputs go to `results/`:

- `results.csv`: metrics for each baseline and each PPO seed
- `equity_curves.png`: portfolio value over the test period

## Results

Test period: 2022-11-30 to 2023-12-31 (397 days). Training period: 2018-03-01 to 2022-10-30. Starting capital $10,000, 0.1% transaction cost, PPO trained for 50,000 steps per seed.

| Strategy | Return | Sharpe | Max drawdown |
|---|---|---|---|
| Buy & Hold | 80.0% | 1.84 | -16.0% |
| **PPO (mean of 5 seeds)** | **53.1%** | **1.25** | **-20.9%** |
| MA Crossover | 19.0% | 0.69 | -27.8% |
| Momentum | 3.5% | 0.27 | -30.4% |

PPO by seed:

| Seed | Return | Sharpe | Max drawdown |
|---|---|---|---|
| 42 | 45.7% | 1.13 | -23.4% |
| 1 | 19.1% | 0.67 | -20.6% |
| 2 | 76.4% | 1.70 | -15.6% |
| 3 | 75.8% | 1.54 | -27.9% |
| 4 | 48.4% | 1.22 | -17.3% |
| std | 23.9% | 0.40 | 4.9% |

![Equity curves](results/equity_curves.png)

What the numbers say:

- The PPO agent beat both rule-based trading strategies on every seed for return, and on average for Sharpe ratio and drawdown.
- It did not beat buy & hold. No seed had a higher return or Sharpe ratio, and only one seed had a smaller drawdown. In a period where all three assets rose, staying fully invested was hard to beat, and the agent pays costs every time it switches.
- Results vary a lot by seed (19% to 76% return). A single run would have been misleading in either direction.

The exact prices used are in `data/prices.csv` and the metrics in `results/results.csv`.

## Limitations

- One test period (late 2022 to end of 2023), which was a rising market for crypto. Results say nothing about a falling market.
- The agent can only hold one asset at a time; it cannot diversify.
- 50,000 training steps with default hyperparameters; no tuning.
- Seed-to-seed variation is large for this kind of problem, which is why several seeds are reported instead of the best one.
- SPY does not trade on weekends; its price is carried forward on those days.

## Files

```
crypto_drl_trading.py   data pipeline, environment, baselines, training, evaluation
tests/test_trading.py   unit tests for the environment, baselines and metrics
requirements.txt
propose.pdf, propose.docx   original project proposal
```

## Author

Boxi Liu
