from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from finance_rl.config import TradingConfig
from finance_rl.data import compute_market_split, load_ohlcv_from_csv, load_ohlcv_from_yahoo
from finance_rl.env import ContinuousTradingEnv, TradingEnv, add_indicators
from finance_rl.metrics import compute_drawdown, summarize_performance
from finance_rl.normalization import NormalizedObservationWrapper
from finance_rl.rl import make_vec_env
from finance_rl.rl.policies import load_policy
from finance_rl.strategy.benchmarks import (
    CostConfig,
    buy_and_hold_curve,
    ma_crossover_curve,
    rsi_curve,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark trading agent and baseline strategies")
    parser.add_argument("--model", type=str, default="models/agent_model")
    parser.add_argument("--model-type", type=str, default="ppo", choices=["ppo", "sac", "lstm_ppo", "dqn"])
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--symbol", type=str, default="NVDA")
    parser.add_argument("--start", type=str, default="2018-01-01")
    parser.add_argument("--end", type=str, default=None)
    parser.add_argument("--interval", type=str, default="1d")
    parser.add_argument("--csv", type=str, default=None)
    parser.add_argument("--train-fraction", type=float, default=0.8)
    parser.add_argument("--norm-stats", type=str, default=None)

    parser.add_argument("--max-exposure", type=float, default=0.9)
    parser.add_argument("--max-leverage", type=float, default=1.0)
    parser.add_argument("--stop-loss-dd", type=float, default=0.2)
    parser.add_argument("--capital-floor", type=float, default=0.75)

    parser.add_argument("--ma-fast", type=int, default=20)
    parser.add_argument("--ma-slow", type=int, default=100)
    parser.add_argument("--rsi-buy", type=float, default=30.0)
    parser.add_argument("--rsi-sell", type=float, default=70.0)

    parser.add_argument("--dashboard-out", type=str, default="plots/metrics_dashboard.png")
    parser.add_argument("--metrics-csv", type=str, default="plots/benchmark_metrics.csv")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = TradingConfig(
        seed=args.seed,
        max_exposure_ratio=args.max_exposure,
        max_leverage=args.max_leverage,
        stop_loss_drawdown=args.stop_loss_dd,
        capital_floor_pct=args.capital_floor,
    )

    if args.csv:
        market = load_ohlcv_from_csv(args.csv)
    else:
        market = load_ohlcv_from_yahoo(
            symbol=args.symbol,
            start=args.start,
            end=args.end,
            interval=args.interval,
        )

    market = add_indicators(market)
    split = compute_market_split(len(market), train_fraction=args.train_fraction, min_history=cfg.window_size)

    env_cls = ContinuousTradingEnv if args.model_type == "sac" else TradingEnv
    env = env_cls(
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
        seed=cfg.seed,
    )

    state_dim = int(env.observation_space.shape[0])
    action_dim = int(env.action_space.n) if args.model_type != "sac" else 1
    device = "cuda" if False else "cpu"
    policy = load_policy(
        model_type=args.model_type,
        model_path=args.model,
        state_dim=state_dim,
        action_dim=action_dim,
        device=device,
        cfg=cfg,
    )

    start_step = split.eval_start
    end_step = split.eval_end

    norm_stats_path = (
        Path(args.norm_stats)
        if args.norm_stats
        else Path(args.model + (".obsnorm.json" if args.model_type == "dqn" else ".vecnormalize.pkl"))
    )

    agent_equity = [cfg.initial_cash]
    if args.model_type == "dqn":
        if not norm_stats_path.exists():
            raise FileNotFoundError(f"Normalization stats not found: {norm_stats_path}")

        eval_env = NormalizedObservationWrapper.load(env, norm_stats_path, update_stats=False)
        obs, _ = eval_env.reset(
            options={"start_step": start_step, "end_step": end_step, "initial_cash_multiplier": 1.0}
        )

        done = False
        while not done:
            action = policy.predict(obs)
            obs, _, terminated, truncated, info = eval_env.step(action)
            done = terminated or truncated
            agent_equity.append(float(info["portfolio_value"]))
    else:
        if not norm_stats_path.exists():
            raise FileNotFoundError(f"Normalization stats not found: {norm_stats_path}")

        eval_vec_env = make_vec_env(
            market=market,
            cfg=cfg,
            model_type=args.model_type,
            n_envs=1,
            seed=args.seed,
            training_start_step=start_step,
            training_end_step=end_step,
            vec_env_type="dummy",
        )

        sb3_vec_env = __import__("stable_baselines3.common.vec_env", fromlist=["VecNormalize"])
        VecNormalize = getattr(sb3_vec_env, "VecNormalize")

        eval_vec_env = VecNormalize.load(str(norm_stats_path), eval_vec_env)
        eval_vec_env.training = False
        eval_vec_env.norm_reward = False

        obs = eval_vec_env.reset()
        done = False
        while not done:
            action = policy.predict(obs)
            obs, _, dones, infos = eval_vec_env.step([action])
            done = bool(dones[0])
            agent_equity.append(float(infos[0]["portfolio_value"]))

    market_eval = market.loc[start_step:end_step].reset_index(drop=True)
    costs = CostConfig(
        fee_rate=cfg.fee_bps / 10_000.0,
        spread=cfg.spread_bps / 10_000.0,
        slippage=cfg.slippage_bps / 10_000.0,
    )

    bh_eq = buy_and_hold_curve(market_eval, cfg.initial_cash, costs)
    ma_eq = ma_crossover_curve(market_eval, cfg.initial_cash, costs, fast=args.ma_fast, slow=args.ma_slow)
    rsi_eq = rsi_curve(
        market_eval,
        cfg.initial_cash,
        costs,
        buy_threshold=args.rsi_buy,
        sell_threshold=args.rsi_sell,
    )

    curves = {
        f"agent_{args.model_type}": np.asarray(agent_equity, dtype=np.float64),
        "buy_hold": np.asarray(bh_eq, dtype=np.float64),
        "ma_crossover": np.asarray(ma_eq, dtype=np.float64),
        "rsi": np.asarray(rsi_eq, dtype=np.float64),
    }

    min_len = min(len(v) for v in curves.values())
    curves = {k: v[:min_len] for k, v in curves.items()}

    metrics_rows = []
    for name, curve in curves.items():
        m = summarize_performance(curve)
        metrics_rows.append(
            {
                "strategy": name,
                "final_value": m["final_value"],
                "total_return": m["total_return"],
                "max_drawdown": m["max_drawdown"],
                "sharpe": m["sharpe"],
            }
        )

    metrics_df = pd.DataFrame(metrics_rows).sort_values(by="sharpe", ascending=False)

    dashboard_path = Path(args.dashboard_out)
    metrics_path = Path(args.metrics_csv)
    dashboard_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(13, 8))

    plt.subplot(2, 1, 1)
    for name, curve in curves.items():
        plt.plot(curve, label=name)
    plt.title("Equity Curve Benchmark")
    plt.ylabel("Portfolio Value")
    plt.grid(alpha=0.3)
    plt.legend(loc="upper left")

    plt.subplot(2, 1, 2)
    for name, curve in curves.items():
        plt.plot(compute_drawdown(curve), label=name)
    plt.title("Drawdown Curve")
    plt.xlabel("Step")
    plt.ylabel("Drawdown")
    plt.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(dashboard_path, dpi=160)
    metrics_df.to_csv(metrics_path, index=False)

    print("Benchmark evaluation complete")
    print(f"Model type: {args.model_type}")
    print(f"Train split: rows [0, {split.train_end}) | Eval split: rows [{split.eval_start}, {split.eval_end}]")
    print(f"Normalization stats: {norm_stats_path}")
    print(f"Dashboard: {dashboard_path}")
    print(f"Metrics CSV: {metrics_path}")
    print(metrics_df.to_string(index=False, float_format=lambda x: f"{x:.6f}"))


if __name__ == "__main__":
    main()
