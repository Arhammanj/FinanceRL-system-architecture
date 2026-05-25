from __future__ import annotations

import numpy as np
import pandas as pd


def compute_regime_series(
    market: pd.DataFrame,
    lookback: int = 63,
    trend_threshold: float = 0.08,
    vol_threshold: float = 0.35,
) -> pd.Series:
    """Compute a per-row primary regime label: bull, bear, or sideways."""
    close = market["close"].astype(float)
    returns = close.pct_change().fillna(0.0)

    trend_return = close / close.shift(lookback) - 1.0
    annualized_vol = returns.rolling(lookback).std() * np.sqrt(252.0)

    labels = np.full(len(market), "sideways", dtype=object)
    labels[trend_return.to_numpy() > trend_threshold] = "bull"
    labels[trend_return.to_numpy() < -trend_threshold] = "bear"

    # Keep volatility info available for diagnostics if needed.
    _ = annualized_vol >= vol_threshold
    return pd.Series(labels, index=market.index)


def detect_primary_regime(
    market: pd.DataFrame,
    step: int,
    lookback: int = 63,
    trend_threshold: float = 0.08,
) -> str:
    """Classify current regime using only history up to the given step."""
    if step <= lookback:
        return "sideways"

    close = market["close"].to_numpy(dtype=np.float64)
    start_price = max(close[step - lookback], 1e-12)
    trend_return = (close[step] / start_price) - 1.0

    if trend_return > trend_threshold:
        return "bull"
    if trend_return < -trend_threshold:
        return "bear"
    return "sideways"
