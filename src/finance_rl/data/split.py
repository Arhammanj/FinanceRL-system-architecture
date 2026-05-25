from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class MarketSplit:
    train_start: int
    train_end: int
    eval_start: int
    eval_end: int


def compute_market_split(total_rows: int, train_fraction: float, min_history: int) -> MarketSplit:
    if not 0.0 < train_fraction < 1.0:
        raise ValueError("train_fraction must be between 0 and 1.")
    if total_rows <= min_history + 2:
        raise ValueError("Not enough rows to create a train/eval split.")

    split_index = int(total_rows * train_fraction)
    split_index = max(min_history + 1, min(split_index, total_rows - 2))

    return MarketSplit(
        train_start=min_history,
        train_end=split_index,
        eval_start=split_index,
        eval_end=total_rows - 1,
    )
