from __future__ import annotations

import numpy as np
import pandas as pd


def _rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)

    avg_gain = gain.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()

    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    return rsi.fillna(50.0)


def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()

    close = out["close"]
    volume = out["volume"]

    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    macd = ema12 - ema26
    macd_signal = macd.ewm(span=9, adjust=False).mean()

    out["rsi"] = _rsi(close, period=14)
    out["macd"] = macd
    out["macd_signal"] = macd_signal
    out["sma_fast"] = close.rolling(10).mean()
    out["sma_slow"] = close.rolling(30).mean()
    out["volatility"] = close.pct_change().rolling(20).std().fillna(0.0)

    vol_mean = volume.rolling(20).mean()
    vol_std = volume.rolling(20).std().replace(0.0, np.nan)
    out["volume_z"] = ((volume - vol_mean) / vol_std).fillna(0.0)

    out = out.dropna().reset_index(drop=True)
    return out
