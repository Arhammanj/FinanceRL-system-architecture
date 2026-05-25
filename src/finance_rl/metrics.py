from __future__ import annotations

import numpy as np


def compute_drawdown(equity_curve: np.ndarray) -> np.ndarray:
    peak = np.maximum.accumulate(equity_curve)
    return np.where(peak > 0.0, (equity_curve - peak) / peak, 0.0)


def compute_sharpe(returns: np.ndarray, periods_per_year: int = 252) -> float:
    if len(returns) < 2:
        return 0.0
    mu = float(np.mean(returns))
    sigma = float(np.std(returns, ddof=1))
    if sigma <= 1e-12:
        return 0.0
    return (mu / sigma) * np.sqrt(periods_per_year)


def summarize_performance(equity_curve: np.ndarray) -> dict[str, float]:
    eq = np.asarray(equity_curve, dtype=np.float64)
    rets = np.diff(eq) / np.maximum(eq[:-1], 1e-12)
    dd = compute_drawdown(eq)
    return {
        "final_value": float(eq[-1]),
        "total_return": float(eq[-1] / max(eq[0], 1e-12) - 1.0),
        "max_drawdown": float(np.min(dd)),
        "sharpe": float(compute_sharpe(rets)),
    }
