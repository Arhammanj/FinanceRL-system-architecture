from __future__ import annotations

from pathlib import Path

import pandas as pd
import yfinance as yf


REQUIRED_COLUMNS = ["open", "high", "low", "close", "volume"]


def _normalize_ohlcv_columns(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out.columns = [str(c).strip().lower() for c in out.columns]

    missing = [c for c in REQUIRED_COLUMNS if c not in out.columns]
    if missing:
        raise ValueError(f"Input data is missing OHLCV columns: {missing}")

    out = out[REQUIRED_COLUMNS].dropna().reset_index(drop=True)
    return out


def load_ohlcv_from_csv(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    return _normalize_ohlcv_columns(df)


def load_ohlcv_from_yahoo(
    symbol: str = "NVDA",
    start: str = "2018-01-01",
    end: str | None = None,
    interval: str = "1d",
    auto_adjust: bool = True,
    cache_path: str | None = None,
) -> pd.DataFrame:
    """Download OHLCV from Yahoo Finance and return normalized lowercase columns."""
    downloaded = yf.download(
        tickers=symbol,
        start=start,
        end=end,
        interval=interval,
        auto_adjust=auto_adjust,
        progress=False,
        actions=False,
        threads=False,
    )

    if downloaded.empty:
        raise ValueError(
            f"No data returned from Yahoo Finance for symbol={symbol}, "
            f"start={start}, end={end}, interval={interval}."
        )

    downloaded = downloaded.reset_index(drop=True)
    market = _normalize_ohlcv_columns(downloaded)

    if cache_path:
        target = Path(cache_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        market.to_csv(target, index=False)

    return market