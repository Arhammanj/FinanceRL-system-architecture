from __future__ import annotations

import numpy as np
import pandas as pd


def generate_synthetic_ohlcv(
    n_steps: int = 10_000,
    start_price: float = 100.0,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate synthetic OHLCV with regime-switching dynamics."""
    rng = np.random.default_rng(seed)

    prices = [start_price]
    drift = 0.00015
    vol = 0.01

    for _ in range(1, n_steps):
        if rng.random() < 0.015:
            drift = rng.uniform(-0.0005, 0.0008)
            vol = rng.uniform(0.004, 0.03)

        shock = rng.normal(0.0, vol)
        next_price = max(1e-3, prices[-1] * np.exp(drift + shock))
        prices.append(next_price)

    close = np.array(prices)
    open_ = np.r_[close[0], close[:-1]]

    intraday_spread = np.abs(rng.normal(0.002, 0.0012, size=n_steps))
    high = np.maximum(open_, close) * (1.0 + intraday_spread)
    low = np.minimum(open_, close) * (1.0 - intraday_spread)

    base_volume = rng.lognormal(mean=12.0, sigma=0.35, size=n_steps)
    abs_return = np.abs(np.diff(np.r_[close[0], close]))
    volume = base_volume * (1.0 + 8.0 * abs_return / np.maximum(close, 1e-6))

    df = pd.DataFrame(
        {
            "open": open_,
            "high": high,
            "low": low,
            "close": close,
            "volume": volume,
        }
    )
    return df
