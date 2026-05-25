from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class CostConfig:
    fee_rate: float
    spread: float
    slippage: float


def _rebalance(
    cash: float,
    shares: float,
    price: float,
    target_exposure: float,
    costs: CostConfig,
) -> tuple[float, float]:
    value = cash + shares * price
    target_exposure = float(np.clip(target_exposure, 0.0, 1.0))
    target_pos_value = target_exposure * value
    current_pos_value = shares * price
    delta = target_pos_value - current_pos_value

    if abs(delta) <= 1e-10:
        return cash, shares

    if delta > 0:
        exec_price = price * (1.0 + costs.spread + costs.slippage)
        shares_delta = delta / max(exec_price, 1e-12)
        notional = shares_delta * exec_price
        fee = notional * costs.fee_rate
        total = notional + fee
        if total > cash:
            scale = cash / max(total, 1e-12)
            shares_delta *= scale
            notional = shares_delta * exec_price
            fee = notional * costs.fee_rate
            total = notional + fee
        cash -= total
        shares += shares_delta
    else:
        exec_price = price * (1.0 - costs.spread - costs.slippage)
        shares_delta = min(shares, abs(delta) / max(price, 1e-12))
        notional = shares_delta * exec_price
        fee = notional * costs.fee_rate
        cash += notional - fee
        shares -= shares_delta

    return max(0.0, cash), max(0.0, shares)


def _run_signals(
    close: np.ndarray,
    target_exposure: np.ndarray,
    initial_cash: float,
    costs: CostConfig,
) -> np.ndarray:
    cash = float(initial_cash)
    shares = 0.0
    equity = np.zeros_like(close, dtype=np.float64)

    for i, px in enumerate(close):
        cash, shares = _rebalance(cash, shares, float(px), float(target_exposure[i]), costs)
        equity[i] = cash + shares * float(px)

    return equity


def buy_and_hold_curve(market: pd.DataFrame, initial_cash: float, costs: CostConfig) -> np.ndarray:
    close = market["close"].to_numpy(dtype=np.float64)
    target = np.ones_like(close, dtype=np.float64)
    return _run_signals(close, target, initial_cash, costs)


def ma_crossover_curve(
    market: pd.DataFrame,
    initial_cash: float,
    costs: CostConfig,
    fast: int = 20,
    slow: int = 100,
) -> np.ndarray:
    close = market["close"].to_numpy(dtype=np.float64)
    fast_ma = pd.Series(close).rolling(fast).mean().to_numpy()
    slow_ma = pd.Series(close).rolling(slow).mean().to_numpy()
    target = np.where(fast_ma > slow_ma, 1.0, 0.0)
    target[:slow] = 0.0
    return _run_signals(close, target, initial_cash, costs)


def rsi_curve(
    market: pd.DataFrame,
    initial_cash: float,
    costs: CostConfig,
    buy_threshold: float = 30.0,
    sell_threshold: float = 70.0,
) -> np.ndarray:
    close = market["close"].to_numpy(dtype=np.float64)
    rsi = market["rsi"].to_numpy(dtype=np.float64)
    target = np.zeros_like(close, dtype=np.float64)

    in_position = False
    for i in range(len(close)):
        if not in_position and rsi[i] <= buy_threshold:
            in_position = True
        elif in_position and rsi[i] >= sell_threshold:
            in_position = False
        target[i] = 1.0 if in_position else 0.0

    return _run_signals(close, target, initial_cash, costs)
