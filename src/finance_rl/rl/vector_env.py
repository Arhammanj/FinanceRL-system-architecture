from __future__ import annotations

from typing import Callable

from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

from finance_rl.config import TradingConfig
from finance_rl.env import ContinuousTradingEnv, TradingEnv


def _make_single_env(
    env_cls,
    market,
    cfg: TradingConfig,
    seed: int,
    training_start_step: int | None,
    training_end_step: int | None,
):
    def _thunk():
        return env_cls(
            market=market,
            window_size=cfg.window_size,
            initial_cash=cfg.initial_cash,
            fee_bps=cfg.fee_bps,
            spread_bps=cfg.spread_bps,
            slippage_bps=cfg.slippage_bps,
            drawdown_penalty=cfg.drawdown_penalty,
            cost_penalty=cfg.cost_penalty,
            max_episode_steps=cfg.max_episode_steps,
            max_exposure_ratio=cfg.max_exposure_ratio,
            max_leverage=cfg.max_leverage,
            stop_loss_drawdown=cfg.stop_loss_drawdown,
            capital_floor_pct=cfg.capital_floor_pct,
            training_start_step=training_start_step,
            training_end_step=training_end_step,
            seed=seed,
        )

    return _thunk


def make_vec_env(
    market,
    cfg: TradingConfig,
    model_type: str,
    n_envs: int,
    seed: int,
    training_start_step: int | None,
    training_end_step: int | None,
    vec_env_type: str = "subproc",
):
    env_cls = ContinuousTradingEnv if model_type == "sac" else TradingEnv
    env_fns: list[Callable[[], object]] = [
        _make_single_env(
            env_cls=env_cls,
            market=market,
            cfg=cfg,
            seed=seed + idx,
            training_start_step=training_start_step,
            training_end_step=training_end_step,
        )
        for idx in range(n_envs)
    ]

    if n_envs <= 1 or vec_env_type == "dummy":
        return DummyVecEnv(env_fns)

    return SubprocVecEnv(env_fns, start_method="spawn")
