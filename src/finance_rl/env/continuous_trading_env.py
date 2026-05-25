from __future__ import annotations

import numpy as np

from .trading_env import TradeOutcome, TradingEnv


class ContinuousTradingEnv(TradingEnv):
    """Continuous-action trading environment for actor-critic algorithms like SAC.

    Action is a scalar in [-1, 1] mapped to target long exposure in [0, max_exposure_ratio].
    """

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        from gymnasium import spaces

        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(1,), dtype=np.float32)

    def _execute_target_exposure(self, target_exposure: float, price: float) -> TradeOutcome:
        portfolio_value = self._portfolio_value(price)
        if portfolio_value <= 0:
            return TradeOutcome(0.0, 0.0, 0.0, price)

        max_exposure = min(self.max_exposure_ratio, self.max_leverage)
        target_exposure = float(np.clip(target_exposure, 0.0, max_exposure))

        current_position_value = self.shares * price
        target_position_value = target_exposure * portfolio_value
        delta_position_value = target_position_value - current_position_value

        if abs(delta_position_value) <= 1e-12:
            return TradeOutcome(0.0, 0.0, 0.0, price)

        if delta_position_value > 0.0:
            buy_impact = 1.0 + self.spread + self.slippage
            execution_price = price * buy_impact
            shares_delta = delta_position_value / max(execution_price, 1e-12)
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
        else:
            sell_impact = 1.0 - self.spread - self.slippage
            execution_price = price * sell_impact
            shares_to_sell = min(self.shares, abs(delta_position_value) / max(price, 1e-12))
            shares_delta = -shares_to_sell
            notional = abs(shares_delta) * execution_price
            fee = notional * self.fee_rate
            proceeds = notional - fee
            self.cash += proceeds
            self.shares += shares_delta

        self.cash = max(0.0, float(self.cash))
        self.shares = max(0.0, float(self.shares))
        return TradeOutcome(notional=float(notional), fee=float(fee), shares_delta=float(shares_delta), execution_price=float(execution_price))

    def step(self, action):
        action_value = float(np.asarray(action, dtype=np.float32).reshape(-1)[0])

        old_value = self._portfolio_value()
        old_drawdown = self._drawdown(old_value)
        force_liquidation = False

        if old_drawdown >= self.stop_loss_drawdown and self.shares > 0:
            force_liquidation = True
            self.stop_loss_triggered = True

        if old_value <= self.initial_cash * self.capital_floor_pct and self.shares > 0:
            force_liquidation = True
            self.capital_floor_triggered = True

        price_now = self._current_price()
        if force_liquidation:
            trade = self._execute_trade(5, price_now)
            effective_action = -1.0
        else:
            target_exposure = ((action_value + 1.0) / 2.0) * min(self.max_exposure_ratio, self.max_leverage)
            trade = self._execute_target_exposure(target_exposure, price_now)
            effective_action = action_value

        self.current_step += 1
        self.steps_taken += 1

        terminated = self.current_step >= self.end_step
        truncated = self.current_step >= len(self.market) - 1

        new_value = self._portfolio_value()
        drawdown = self._drawdown(new_value)

        raw_return = np.log(max(new_value, 1e-8) / max(old_value, 1e-8))
        trade_cost_ratio = trade.fee / max(old_value, 1e-8)

        reward = raw_return - self.drawdown_penalty * drawdown - self.cost_penalty * trade_cost_ratio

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
            "requested_action": action_value,
            "effective_action": effective_action,
            "forced_liquidation": force_liquidation,
            "stop_loss_triggered": self.stop_loss_triggered,
            "capital_floor_triggered": self.capital_floor_triggered,
        }

        return obs, float(reward), terminated, truncated, info
