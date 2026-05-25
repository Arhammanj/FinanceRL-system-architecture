from __future__ import annotations

from dataclasses import dataclass

import gymnasium as gym
import numpy as np
import pandas as pd
from gymnasium import spaces


@dataclass
class TradeOutcome:
    notional: float
    fee: float
    shares_delta: float
    execution_price: float


class TradingEnv(gym.Env):
    """
    Risk-aware trading environment with realistic frictions.

    Actions:
    0 = strong buy
    1 = buy
    2 = hold
    3 = sell
    4 = strong sell
    Internal:
    5 = full liquidation (used by risk manager)
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        market: pd.DataFrame,
        window_size: int = 30,
        initial_cash: float = 10_000.0,
        fee_bps: float = 10.0,
        spread_bps: float = 4.0,
        slippage_bps: float = 3.0,
        drawdown_penalty: float = 0.08,
        cost_penalty: float = 1.0,
        max_episode_steps: int = 512,
        max_exposure_ratio: float = 0.9,
        max_leverage: float = 1.0,
        stop_loss_drawdown: float = 0.2,
        capital_floor_pct: float = 0.75,
        training_start_step: int | None = None,
        training_end_step: int | None = None,
        initial_cash_jitter: float = 0.10,
        seed: int = 42,
    ) -> None:
        super().__init__()

        required_columns = {
            "open",
            "high",
            "low",
            "close",
            "volume",
            "rsi",
            "macd",
            "macd_signal",
            "sma_fast",
            "sma_slow",
            "volatility",
            "volume_z",
        }
        missing = required_columns - set(market.columns)
        if missing:
            raise ValueError(f"Market data is missing required columns: {sorted(missing)}")

        self.market = market.reset_index(drop=True)
        self.window_size = window_size
        self.initial_cash = float(initial_cash)

        self.fee_rate = fee_bps / 10_000.0
        self.spread = spread_bps / 10_000.0
        self.slippage = slippage_bps / 10_000.0

        self.drawdown_penalty = drawdown_penalty
        self.cost_penalty = cost_penalty
        self.max_episode_steps = max_episode_steps

        self.max_exposure_ratio = float(max_exposure_ratio)
        self.max_leverage = float(max_leverage)
        self.stop_loss_drawdown = float(stop_loss_drawdown)
        self.capital_floor_pct = float(capital_floor_pct)
        self.training_start_step = training_start_step
        self.training_end_step = training_end_step
        self.initial_cash_jitter = max(0.0, float(initial_cash_jitter))

        self._rng = np.random.default_rng(seed)

        self.action_space = spaces.Discrete(5)
        self.indicator_keys = [
            "rsi",
            "macd",
            "macd_signal",
            "sma_fast",
            "sma_slow",
            "volatility",
            "volume_z",
        ]

        obs_size = self.window_size + len(self.indicator_keys) + 5
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(obs_size,), dtype=np.float32
        )

        self.current_step = 0
        self.start_step = 0
        self.end_step = 0
        self.steps_taken = 0

        self.cash = self.initial_cash
        self.shares = 0.0
        self.prev_value = self.initial_cash
        self.peak_value = self.initial_cash
        self.stop_loss_triggered = False
        self.capital_floor_triggered = False
        self.episode_initial_cash = float(self.initial_cash)

    def _current_price(self) -> float:
        return float(self.market.loc[self.current_step, "close"])

    def _portfolio_value(self, price: float | None = None) -> float:
        p = self._current_price() if price is None else float(price)
        return float(self.cash + self.shares * p)

    def _drawdown(self, portfolio_value: float) -> float:
        self.peak_value = max(self.peak_value, portfolio_value)
        if self.peak_value <= 0:
            return 0.0
        return max(0.0, (self.peak_value - portfolio_value) / self.peak_value)

    def _execute_trade(self, action: int, price: float) -> TradeOutcome:
        notional = 0.0
        fee = 0.0
        shares_delta = 0.0

        buy_impact = 1.0 + self.spread + self.slippage
        sell_impact = 1.0 - self.spread - self.slippage
        portfolio_value = self._portfolio_value(price)
        max_position_value = min(self.max_exposure_ratio, self.max_leverage) * portfolio_value
        current_position_value = self.shares * price

        if action == 0:
            target_cash_fraction = 0.50
            spend = self.cash * target_cash_fraction
            execution_price = price * buy_impact

            remaining_position_value = max(0.0, max_position_value - current_position_value)
            spend = min(spend, remaining_position_value)

            shares_delta = spend / execution_price if execution_price > 0 else 0.0
            notional = shares_delta * execution_price
            fee = notional * self.fee_rate
            total_cost = notional + fee
            if total_cost > self.cash:
                scale = self.cash / max(total_cost, 1e-12)
                shares_delta *= scale
                notional = shares_delta * execution_price
                fee = notional * self.fee_rate
                total_cost = notional + fee
            self.cash -= total_cost
            self.shares += shares_delta

        elif action == 1:
            target_cash_fraction = 0.25
            spend = self.cash * target_cash_fraction
            execution_price = price * buy_impact

            remaining_position_value = max(0.0, max_position_value - current_position_value)
            spend = min(spend, remaining_position_value)

            shares_delta = spend / execution_price if execution_price > 0 else 0.0
            notional = shares_delta * execution_price
            fee = notional * self.fee_rate
            total_cost = notional + fee
            if total_cost > self.cash:
                scale = self.cash / max(total_cost, 1e-12)
                shares_delta *= scale
                notional = shares_delta * execution_price
                fee = notional * self.fee_rate
                total_cost = notional + fee
            self.cash -= total_cost
            self.shares += shares_delta

        elif action == 3:
            target_share_fraction = 0.25
            shares_delta = -self.shares * target_share_fraction
            execution_price = price * sell_impact
            notional = abs(shares_delta) * execution_price
            fee = notional * self.fee_rate
            proceeds = notional - fee
            self.cash += proceeds
            self.shares += shares_delta

        elif action == 4:
            target_share_fraction = 0.50
            shares_delta = -self.shares * target_share_fraction
            execution_price = price * sell_impact
            notional = abs(shares_delta) * execution_price
            fee = notional * self.fee_rate
            proceeds = notional - fee
            self.cash += proceeds
            self.shares += shares_delta

        elif action == 5:
            execution_price = price * sell_impact
            shares_delta = -self.shares
            notional = abs(shares_delta) * execution_price
            fee = notional * self.fee_rate
            proceeds = notional - fee
            self.cash += proceeds
            self.shares += shares_delta

        else:
            execution_price = price

        self.cash = max(0.0, float(self.cash))
        self.shares = max(0.0, float(self.shares))
        return TradeOutcome(
            notional=float(notional),
            fee=float(fee),
            shares_delta=float(shares_delta),
            execution_price=float(execution_price),
        )

    def _build_observation(self) -> np.ndarray:
        window = self.market.loc[
            self.current_step - self.window_size : self.current_step - 1, "close"
        ].to_numpy(dtype=np.float32)
        current_price = max(1e-6, self._current_price())
        price_window = (window / current_price) - 1.0

        row = self.market.loc[self.current_step]
        indicators = np.array(
            [
                row["rsi"] / 100.0,
                row["macd"] / current_price,
                row["macd_signal"] / current_price,
                (row["sma_fast"] / current_price) - 1.0,
                (row["sma_slow"] / current_price) - 1.0,
                row["volatility"],
                row["volume_z"],
            ],
            dtype=np.float32,
        )

        value = self._portfolio_value(current_price)
        unrealized_pnl = (current_price - row["open"]) * self.shares
        drawdown = self._drawdown(value)

        cash_ratio = self.cash / max(value, 1e-6)
        position_value = self.shares * current_price
        position_ratio = position_value / max(value, 1e-6)
        portfolio_return = (value / self.episode_initial_cash) - 1.0
        pnl_ratio = unrealized_pnl / max(value, 1e-6)

        account = np.array(
            [cash_ratio, position_ratio, portfolio_return, pnl_ratio, drawdown],
            dtype=np.float32,
        )

        obs = np.concatenate([price_window, indicators, account]).astype(np.float32)
        return obs

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        if seed is not None:
            self._rng = np.random.default_rng(seed)

        options = options or {}
        fixed_start = options.get("start_step")
        fixed_end = options.get("end_step")

        if fixed_start is not None or fixed_end is not None:
            if fixed_start is None or fixed_end is None:
                raise ValueError(
                    "Both start_step and end_step must be provided together in reset options."
                )

            self.start_step = int(fixed_start)
            self.end_step = int(fixed_end)

            if self.start_step < self.window_size:
                raise ValueError(
                    f"start_step must be >= window_size ({self.window_size})."
                )
            if self.end_step <= self.start_step:
                raise ValueError("end_step must be greater than start_step.")
            if self.end_step >= len(self.market):
                raise ValueError(
                    "end_step must be less than the number of market rows."
                )
        else:
            min_start = self.window_size
            max_start = len(self.market) - self.max_episode_steps - 2
            if max_start <= min_start:
                self.start_step = min_start
                self.end_step = len(self.market) - 1
            else:
                self.start_step = int(self._rng.integers(min_start, max_start))
                self.end_step = self.start_step + self.max_episode_steps

        self.current_step = self.start_step
        self.steps_taken = 0

        self.cash = float(self.initial_cash)
        self.shares = 0.0
        self.prev_value = float(self.initial_cash)
        self.peak_value = float(self.initial_cash)
        self.stop_loss_triggered = False
        self.capital_floor_triggered = False

        obs = self._build_observation()
        return obs, {}

    def step(self, action: int):
        action = int(action)
        if action < 0 or action > 4:
            raise ValueError("Action must be an integer in [0, 4].")

        old_value = self._portfolio_value()
        old_drawdown = self._drawdown(old_value)
        force_liquidation = False

        if old_drawdown >= self.stop_loss_drawdown and self.shares > 0:
            force_liquidation = True
            self.stop_loss_triggered = True

        if old_value <= self.episode_initial_cash * self.capital_floor_pct and self.shares > 0:
            force_liquidation = True
            self.capital_floor_triggered = True

        price_now = self._current_price()
        effective_action = 5 if force_liquidation else action
        trade = self._execute_trade(effective_action, price_now)

        self.current_step += 1
        self.steps_taken += 1

        terminated = self.current_step >= self.end_step
        truncated = self.current_step >= len(self.market) - 1

        new_value = self._portfolio_value()
        drawdown = self._drawdown(new_value)

        raw_return = np.log(max(new_value, 1e-8) / max(old_value, 1e-8))
        trade_cost_ratio = trade.fee / max(old_value, 1e-8)

        reward = (
            raw_return
            - self.drawdown_penalty * drawdown
            - self.cost_penalty * trade_cost_ratio
        )

        self.prev_value = new_value
        obs = self._build_observation()
        info = {
            "portfolio_value": new_value,
            "cash": self.cash,
            "shares": self.shares,
            "drawdown": drawdown,
            "raw_return": float(raw_return),
            "trade_fee": trade.fee,
            "trade_notional": trade.notional,
            "trade_price": trade.execution_price,
            "steps_taken": self.steps_taken,
            "requested_action": action,
            "effective_action": effective_action,
            "forced_liquidation": force_liquidation,
            "stop_loss_triggered": self.stop_loss_triggered,
            "capital_floor_triggered": self.capital_floor_triggered,
        }

        return obs, float(reward), terminated, truncated, info
