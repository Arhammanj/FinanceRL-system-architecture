# FinanceRL: Regime-Aware RL Trading System

FinanceRL is a full reinforcement learning trading research system built around NVDA market data. It simulates a realistic market, trains an agent under risk constraints, benchmarks that agent against classical strategies, and evaluates results with walk-forward splits, regime-aware routing, and normalized observations.

The project now includes:

- Real NVDA data ingestion from Yahoo Finance or CSV
- A single-asset market simulator with fees, spread, slippage, stop-loss, leverage control, and capital protection rules
- Explicit train/evaluation split so the model trains on the earlier portion of history and is benchmarked on the holdout tail
- Vectorized training with multiple parallel environments for PPO, SAC, and LSTM+PPO
- Persisted observation normalization for both SB3 and DQN inference
- PPO as the default RL backbone
- SAC for continuous position sizing
- LSTM + PPO hybrid support
- Optional DQN baseline and regime-specialist routing
- Strategy benchmarks against moving average crossover, RSI, and buy-and-hold
- A metrics dashboard with equity curve, drawdown curve, total return, final value, and Sharpe ratio

## What This System Does

At a high level, the pipeline works like this:

1. Load NVDA OHLCV data from Yahoo Finance or a local CSV file.
2. Add technical indicators such as RSI, MACD, moving averages, volatility, and volume z-score.
3. Split the data into a training region and an unseen evaluation holdout region.
4. Train an RL policy on the training region using normalized observations and realistic trading frictions.
5. Evaluate the policy on the holdout region.
6. Compare the policy against baseline strategies.
7. Save plots and metrics for inspection.

## Repository Layout

- `src/finance_rl/data/market.py` Yahoo Finance / CSV OHLCV loaders
- `src/finance_rl/data/split.py` shared train/eval split helper
- `src/finance_rl/data/synthetic.py` synthetic OHLCV generator for optional experiments
- `src/finance_rl/env/indicators.py` RSI, MACD, moving averages, volatility, and volume features
- `src/finance_rl/env/trading_env.py` discrete-action RL trading environment
- `src/finance_rl/env/continuous_trading_env.py` continuous-action environment for SAC
- `src/finance_rl/normalization.py` running observation normalizer for DQN
- `src/finance_rl/metrics.py` drawdown and Sharpe helpers
- `src/finance_rl/strategy/benchmarks.py` buy-and-hold, MA crossover, and RSI benchmark strategies
- `src/finance_rl/strategy/regime.py` regime detection helpers
- `src/finance_rl/strategy/policy_router.py` adaptive policy routing
- `src/finance_rl/rl/vector_env.py` vectorized training environment builder
- `src/finance_rl/rl/policies.py` unified policy loader for DQN, PPO, SAC, and LSTM+PPO
- `train.py` training entry point
- `evaluate.py` benchmarking and dashboard entry point

## Environment Design

### Observations

The environment exposes a state vector made of:

- Recent normalized close-price history
- RSI
- MACD
- MACD signal
- Fast moving average
- Slow moving average
- Rolling volatility
- Volume z-score
- Cash ratio
- Position ratio
- Portfolio return vs starting capital
- Unrealized PnL ratio
- Current drawdown

This is the feature set the agent sees at each step.

### Actions

The discrete environment uses 5 actions:

- Strong buy
- Buy
- Hold
- Sell
- Strong sell

For SAC, the project also provides a continuous-action environment that maps a scalar action to a target exposure level.

### Market Frictions

The simulator includes realistic friction so the agent cannot exploit idealized assumptions:

- Transaction fees
- Bid/ask spread
- Slippage
- Max exposure limit
- Leverage cap
- Stop-loss liquidation logic
- Capital floor liquidation logic

These constraints are enforced inside the environment rather than only being approximated in the reward.

### Episode Randomization

Each training episode is randomized in two ways:

- The episode start date is sampled from inside the training window
- Initial capital is jittered by approximately +/-10%

This prevents the agent from memorizing a fixed path through the market and gives it broader state coverage.

## Train / Evaluation Split

The project uses one shared split helper so training and evaluation stay aligned.

Default behavior:

- Training uses the first 80% of the selected market history
- Evaluation uses the remaining 20% holdout tail

This is intentionally not a random split. Financial time series are non-stationary, so the system keeps the later unseen region for benchmarking.

The split is computed in:

- `src/finance_rl/data/split.py`

And used by:

- `train.py`
- `evaluate.py`

## Observation Normalization

Raw market features are on very different scales. A price of 450, a volume value in the millions, and an RSI of 65 should not enter the network unscaled.

The project now handles this in two ways:

- PPO, SAC, and LSTM+PPO use SB3 `VecNormalize`
- DQN uses a persisted running observation normalizer

The normalization statistics are saved alongside the model and reused during evaluation so the inference transform matches training.

Saved stats files:

- PPO / SAC / LSTM+PPO: `*.vecnormalize.pkl`
- DQN: `*.obsnorm.json`

## Regime Handling

The system includes regime-aware components for non-stationary markets:

- Regime detection helpers that classify periods as bull, bear, or sideways
- Optional regime-specialist DQN policies
- An adaptive policy router that can switch to a specialist based on the current regime

This is mainly useful when you want one policy for each broad market condition instead of forcing one behavior to fit all regimes.

## RL Models

### PPO

PPO is the default training path.

Why it is preferred here:

- Stable training behavior
- Works well with vectorized environments
- A strong baseline for noisy financial tasks

### SAC

SAC is supported using the continuous-action environment.

Why it matters:

- Continuous position sizing
- Better fit when you want exposure control instead of only discrete buy/sell choices

### LSTM + PPO

The recurrent PPO variant is included for temporal memory.

Why it matters:

- Can capture longer price patterns
- Useful when regime shifts and delayed effects matter

### DQN

DQN remains supported as a baseline.

It is still useful for comparison, but the current project favors actor-critic methods for the main training path because they are generally more stable in noisy finance settings.

## Strategy Benchmarks

The evaluation pipeline compares the trained policy against three benchmarks:

- Buy and hold
- Moving average crossover
- RSI strategy

These are calculated on the same evaluation holdout region as the agent, so the comparison is apples-to-apples.

## Metrics Dashboard

The dashboard generated by evaluation includes:

- Equity curve
- Drawdown curve
- Sharpe ratio
- Final portfolio value
- Total return
- Maximum drawdown

The metrics are saved to a CSV and the dashboard is saved as a plot.

## Installation

```powershell
py -m pip install -U pip
py -m pip install -e .
```

## Training Examples

### PPO on NVDA

```powershell
py train.py --model-type ppo --symbol NVDA --start 2018-01-01 --timesteps 250000 --seed 42
```

### SAC on NVDA

```powershell
py train.py --model-type sac --symbol NVDA --timesteps 300000
```

### LSTM + PPO

```powershell
py train.py --model-type lstm_ppo --symbol NVDA --timesteps 300000
```

### DQN baseline

```powershell
py train.py --model-type dqn --symbol NVDA --episodes 120
```

### More parallel environments

```powershell
py train.py --model-type ppo --symbol NVDA --n-envs 16 --vec-env-type subproc
```

### Hard risk constraints

```powershell
py train.py --symbol NVDA --max-exposure 0.8 --stop-loss-dd 0.18 --capital-floor 0.8
```

### Regime specialists with DQN

```powershell
py train.py --model-type dqn --symbol NVDA --train-regime-specialists --specialist-episodes 80 --router-meta-out models/regime_router.json
```

### Train from a CSV file

CSV must contain:

- `open`
- `high`
- `low`
- `close`
- `volume`

```powershell
py train.py --csv data/nvda_ohlcv.csv --model-type ppo --timesteps 250000
```

## Evaluation Examples

### PPO benchmark

```powershell
py evaluate.py --model-type ppo --model models/agent_model --symbol NVDA --start 2018-01-01
```

### SAC benchmark

```powershell
py evaluate.py --model-type sac --model models/agent_model --symbol NVDA --start 2018-01-01
```

### DQN benchmark

```powershell
py evaluate.py --model-type dqn --model models/agent_model --symbol NVDA --start 2018-01-01
```

The evaluation script automatically uses the same holdout split logic as training.

## Command-Line Options

### `train.py`

Important flags:

- `--model-type`: `ppo`, `sac`, `lstm_ppo`, or `dqn`
- `--n-envs`: number of parallel environments for SB3 training
- `--vec-env-type`: `subproc` or `dummy`
- `--train-fraction`: fraction of the history used for training
- `--max-exposure`: maximum portfolio exposure
- `--max-leverage`: leverage cap
- `--stop-loss-dd`: stop-loss drawdown threshold
- `--capital-floor`: capital protection threshold
- `--train-regime-specialists`: train extra DQN policies for different regimes
- `--norm-stats-out`: override normalization stats path

### `evaluate.py`

Important flags:

- `--model-type`: model family being loaded
- `--train-fraction`: split point between training and evaluation
- `--ma-fast`: fast moving average window
- `--ma-slow`: slow moving average window
- `--rsi-buy`: RSI buy threshold
- `--rsi-sell`: RSI sell threshold
- `--dashboard-out`: output path for the dashboard image
- `--metrics-csv`: output path for metrics CSV
- `--norm-stats`: optional explicit normalization stats path

## Outputs

Typical outputs are:

- `models/agent_model`
- `models/agent_model.vecnormalize.pkl` or `models/agent_model.obsnorm.json`
- `plots/training_curve.png`
- `plots/metrics_dashboard.png`
- `plots/benchmark_metrics.csv`
- `models/regime_router.json`

## Notes on Design Choices

A few things in this project are deliberate:

- The environment is single-asset because the goal here is to learn trading behavior, not build a portfolio optimizer.
- The RL policy is separated from the risk manager. The agent proposes behavior; the environment enforces hard constraints.
- Reward shaping is not the only line of defense. Capital protection is also handled through explicit liquidation rules.
- Benchmarking is done on holdout history rather than the same data used for fitting.
- Observation normalization is persisted so inference uses the same scaling as training.

## Project Goal

The goal is not to predict price direction directly. The goal is to train a quantitative trading policy that balances return, cost, volatility, drawdown, regime shifts, and capital protection under realistic market friction.

## Disclaimer

This repository is for research and simulation only. It is not financial advice and does not guarantee real-world performance.
