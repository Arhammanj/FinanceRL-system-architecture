from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from finance_rl.agent import DQNAgent

from .regime import detect_primary_regime


@dataclass
class RoutingDecision:
    action: int
    regime: str
    policy_name: str


class AdaptivePolicyRouter:
    """Route actions to a regime specialist if available, otherwise use base policy."""

    def __init__(
        self,
        base_agent: DQNAgent,
        market: pd.DataFrame,
        specialists: dict[str, DQNAgent] | None = None,
        lookback: int = 63,
        trend_threshold: float = 0.08,
    ) -> None:
        self.base_agent = base_agent
        self.market = market
        self.specialists = specialists or {}
        self.lookback = lookback
        self.trend_threshold = trend_threshold

    def act(self, state, step: int, greedy: bool = True) -> RoutingDecision:
        regime = detect_primary_regime(
            market=self.market,
            step=step,
            lookback=self.lookback,
            trend_threshold=self.trend_threshold,
        )
        specialist = self.specialists.get(regime)

        if specialist is not None:
            action = specialist.act(state, greedy=greedy)
            return RoutingDecision(action=action, regime=regime, policy_name=regime)

        action = self.base_agent.act(state, greedy=greedy)
        return RoutingDecision(action=action, regime=regime, policy_name="base")
