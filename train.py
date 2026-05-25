from __future__ import annotations

import argparse
import importlib
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from tqdm import trange

from finance_rl.agent import DQNAgent, DQNHyperParams
from finance_rl.config import TradingConfig
from finance_rl.data import compute_market_split, load_ohlcv_from_csv, load_ohlcv_from_yahoo
from finance_rl.env import ContinuousTradingEnv, TradingEnv, add_indicators
from finance_rl.normalization import NormalizedObservationWrapper
from finance_rl.rl import make_vec_env
from finance_rl.strategy import compute_regime_series


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train trading agents (PPO/SAC/LSTM+PPO/DQN)")
    parser.add_argument("--model-type", type=str, default="ppo", choices=["ppo", "sac", "lstm_ppo", "dqn"])
    parser.add_argument("--timesteps", type=int, default=250_000)
    parser.add_argument("--episodes", type=int, default=120)
    parser.add_argument("--n-envs", type=int, default=8)
    parser.add_argument("--vec-env-type", type=str, default="subproc", choices=["subproc", "dummy"])
    parser.add_argument("--train-fraction", type=float, default=0.8)
    parser.add_argument("--norm-stats-out", type=str, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--symbol", type=str, default="NVDA")
    parser.add_argument("--start", type=str, default="2018-01-01")
    parser.add_argument("--end", type=str, default=None)
    parser.add_argument("--interval", type=str, default="1d")
    parser.add_argument("--csv", type=str, default=None)
    parser.add_argument("--cache-csv", type=str, default="data/nvda_ohlcv.csv")

    parser.add_argument("--max-exposure", type=float, default=0.9)
    parser.add_argument("--max-leverage", type=float, default=1.0)
    parser.add_argument("--stop-loss-dd", type=float, default=0.2)
    parser.add_argument("--capital-floor", type=float, default=0.75)

    parser.add_argument("--train-regime-specialists", action="store_true")
    parser.add_argument("--specialist-episodes", type=int, default=80)
    parser.add_argument("--regime-lookback", type=int, default=63)
    parser.add_argument("--regime-trend-threshold", type=float, default=0.08)
    parser.add_argument("--regime-vol-threshold", type=float, default=0.35)
    parser.add_argument("--router-meta-out", type=str, default="models/regime_router.json")

    parser.add_argument("--model-out", type=str, default="models/agent_model")
    parser.add_argument("--plot-out", type=str, default="plots/training_curve.png")
    return parser.parse_args()


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


def build_hparams(cfg: TradingConfig) -> DQNHyperParams:
    return DQNHyperParams(
        learning_rate=cfg.learning_rate,
        gamma=cfg.gamma,
        batch_size=cfg.batch_size,
        replay_size=cfg.replay_size,
        min_replay_size=cfg.min_replay_size,
        epsilon_start=cfg.epsilon_start,
        epsilon_end=cfg.epsilon_end,
        epsilon_decay=cfg.epsilon_decay,
        hidden_size=cfg.hidden_size,
        use_double_dqn=True,
    )


def make_env(cfg: TradingConfig, market, model_type: str, training_start_step: int | None = None, training_end_step: int | None = None):
    env_cls = ContinuousTradingEnv if model_type == "sac" else TradingEnv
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
        seed=cfg.seed,
    )


def make_training_vec_env(
    cfg: TradingConfig,
    market,
    model_type: str,
    n_envs: int,
    seed: int,
    train_fraction: float,
    vec_env_type: str,
):
    split = compute_market_split(len(market), train_fraction=train_fraction, min_history=cfg.window_size)
    return make_vec_env(
        market=market,
        cfg=cfg,
        model_type=model_type,
        n_envs=max(1, n_envs),
        seed=seed,
        training_start_step=split.train_start,
        training_end_step=split.train_end,
        vec_env_type=vec_env_type,
    )


def train_agent(
    env: TradingEnv,
    agent: DQNAgent,
    episodes: int,
    target_update_steps: int,
    forced_starts: np.ndarray | None = None,
) -> tuple[list[float], list[float], list[float]]:
    rewards: list[float] = []
    end_values: list[float] = []
    losses: list[float] = []
    global_step = 0

    for _ in trange(episodes, desc="Training", unit="episode"):
        if forced_starts is not None and len(forced_starts) > 0:
            start_step = int(np.random.choice(forced_starts))
            end_step = min(start_step + env.max_episode_steps, len(env.market) - 1)
            state, _ = env.reset(options={"start_step": start_step, "end_step": end_step})
        else:
            state, _ = env.reset()

        done = False
        episode_reward = 0.0
        last_info = {"portfolio_value": env.initial_cash}

        while not done:
            action = agent.act(state)
            next_state, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated

            agent.remember(state, action, reward, next_state, done)
            loss = agent.train_step()
            if loss is not None:
                losses.append(loss)

            state = next_state
            episode_reward += reward
            last_info = info
            global_step += 1

            if global_step % target_update_steps == 0:
                agent.update_target()

        rewards.append(episode_reward)
        end_values.append(float(last_info["portfolio_value"]))

    return rewards, end_values, losses


def train_sb3_agent(env, cfg: TradingConfig, model_type: str, timesteps: int, seed: int, device: str):
    model_type = model_type.lower()

    if model_type == "ppo":
        sb3 = importlib.import_module("stable_baselines3")
        PPO = getattr(sb3, "PPO")

        model = PPO(
            "MlpPolicy",
            env,
            learning_rate=cfg.learning_rate,
            gamma=cfg.gamma,
            batch_size=64,
            n_steps=512,
            seed=seed,
            device=device,
            verbose=0,
        )
    elif model_type == "sac":
        sb3 = importlib.import_module("stable_baselines3")
        SAC = getattr(sb3, "SAC")

        model = SAC(
            "MlpPolicy",
            env,
            learning_rate=cfg.learning_rate,
            gamma=cfg.gamma,
            batch_size=cfg.batch_size,
            buffer_size=cfg.replay_size,
            learning_starts=cfg.min_replay_size,
            seed=seed,
            device=device,
            verbose=0,
        )
    elif model_type == "lstm_ppo":
        sb3_contrib = importlib.import_module("sb3_contrib")
        RecurrentPPO = getattr(sb3_contrib, "RecurrentPPO")

        model = RecurrentPPO(
            "MlpLstmPolicy",
            env,
            learning_rate=cfg.learning_rate,
            gamma=cfg.gamma,
            batch_size=64,
            n_steps=128,
            seed=seed,
            device=device,
            verbose=0,
        )
    else:
        raise ValueError(f"Unsupported SB3 model_type: {model_type}")

    model.learn(total_timesteps=timesteps, progress_bar=True)
    return model


def get_norm_stats_path(model_path: Path, override: str | None, suffix: str) -> Path:
    if override:
        return Path(override)
    return model_path.with_name(model_path.name + suffix)


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    cfg = TradingConfig(
        seed=args.seed,
        episodes=args.episodes,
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
            cache_path=args.cache_csv,
        )

    market = add_indicators(market)

    train_vec_env = None
    env = None

    if args.model_type == "dqn":
        split = compute_market_split(len(market), train_fraction=args.train_fraction, min_history=cfg.window_size)
        env = make_env(
            cfg,
            market,
            args.model_type,
            training_start_step=split.train_start,
            training_end_step=split.train_end,
        )
        env = NormalizedObservationWrapper(env, update_stats=True)
    else:
        split = compute_market_split(len(market), train_fraction=args.train_fraction, min_history=cfg.window_size)
        train_vec_env = make_training_vec_env(
            cfg=cfg,
            market=market,
            model_type=args.model_type,
            n_envs=args.n_envs,
            seed=args.seed,
            train_fraction=args.train_fraction,
            vec_env_type=args.vec_env_type,
        )
        sb3_vec_env = importlib.import_module("stable_baselines3.common.vec_env")
        VecNormalize = getattr(sb3_vec_env, "VecNormalize")

        train_vec_env = VecNormalize(train_vec_env, norm_obs=True, norm_reward=False, clip_obs=10.0)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    rewards: list[float] = []
    end_values: list[float] = []
    losses: list[float] = []

    model_path = Path(args.model_out)
    model_path.parent.mkdir(parents=True, exist_ok=True)

    if args.model_type == "dqn":
        state_dim = int(env.observation_space.shape[0])
        action_dim = int(env.action_space.n)
        hp = build_hparams(cfg)
        agent = DQNAgent(state_dim=state_dim, action_dim=action_dim, device=device, hparams=hp)

        rewards, end_values, losses = train_agent(
            env=env,
            agent=agent,
            episodes=cfg.episodes,
            target_update_steps=cfg.target_update_steps,
        )
        agent.save(str(model_path))
        norm_stats_path = get_norm_stats_path(model_path, args.norm_stats_out, ".obsnorm.json")
        env.save(str(norm_stats_path))
    else:
        sb3_model = train_sb3_agent(
            env=train_vec_env,
            cfg=cfg,
            model_type=args.model_type,
            timesteps=args.timesteps,
            seed=args.seed,
            device=device,
        )
        sb3_model.save(str(model_path))
        norm_stats_path = get_norm_stats_path(model_path, args.norm_stats_out, ".vecnormalize.pkl")
        train_vec_env.save(str(norm_stats_path))

    if args.train_regime_specialists and args.model_type == "dqn":
        hp = build_hparams(cfg)
        regime_series = compute_regime_series(
            market,
            lookback=args.regime_lookback,
            trend_threshold=args.regime_trend_threshold,
            vol_threshold=args.regime_vol_threshold,
        )

        specialist_paths: dict[str, str] = {}
        for regime_name in ["bull", "bear", "sideways"]:
            starts = np.where(regime_series.to_numpy() == regime_name)[0]
            starts = starts[(starts >= cfg.window_size) & (starts < len(market) - 2)]

            if len(starts) == 0:
                continue

            specialist_hp = build_hparams(cfg)
            specialist_hp.min_replay_size = min(500, cfg.min_replay_size)
            specialist = DQNAgent(
                state_dim=state_dim,
                action_dim=action_dim,
                device=device,
                hparams=specialist_hp,
            )

            print(
                f"Training specialist policy for regime={regime_name} on {len(starts)} eligible start points"
            )
            train_agent(
                env=env,
                agent=specialist,
                episodes=args.specialist_episodes,
                target_update_steps=cfg.target_update_steps,
                forced_starts=starts,
            )

            specialist_path = model_path.with_name(f"dqn_{regime_name}.pt")
            specialist.save(str(specialist_path))
            specialist_paths[regime_name] = str(specialist_path)

        router_meta_path = Path(args.router_meta_out)
        router_meta_path.parent.mkdir(parents=True, exist_ok=True)
        router_meta = {
            "base_model": str(model_path),
            "specialists": specialist_paths,
            "regime_lookback": args.regime_lookback,
            "regime_trend_threshold": args.regime_trend_threshold,
            "regime_vol_threshold": args.regime_vol_threshold,
        }
        router_meta_path.write_text(json.dumps(router_meta, indent=2), encoding="utf-8")
        print(f"Regime router metadata saved to: {router_meta_path}")
    elif args.train_regime_specialists:
        print("Regime specialist training is currently only enabled for model_type=dqn.")

    plot_path = Path(args.plot_out)
    plot_path.parent.mkdir(parents=True, exist_ok=True)

    if rewards and end_values:
        plt.figure(figsize=(12, 5))
        plt.subplot(1, 2, 1)
        plt.plot(rewards, label="Episode reward")
        plt.title("Reward trajectory")
        plt.xlabel("Episode")
        plt.ylabel("Reward")
        plt.grid(alpha=0.3)

        plt.subplot(1, 2, 2)
        plt.plot(end_values, label="Final portfolio value", color="tab:green")
        plt.title("End portfolio value")
        plt.xlabel("Episode")
        plt.ylabel("Value")
        plt.grid(alpha=0.3)

        plt.tight_layout()
        plt.savefig(plot_path, dpi=160)
    else:
        plt.figure(figsize=(8, 4))
        plt.text(0.05, 0.6, f"model_type={args.model_type}", fontsize=12)
        plt.text(0.05, 0.45, f"timesteps={args.timesteps}", fontsize=12)
        plt.text(0.05, 0.30, "Use evaluate.py for full dashboard metrics.", fontsize=11)
        plt.axis("off")
        plt.tight_layout()
        plt.savefig(plot_path, dpi=160)

    avg_reward = float(np.mean(rewards[-20:])) if rewards else 0.0
    avg_end_value = float(np.mean(end_values[-20:])) if end_values else cfg.initial_cash
    avg_loss = float(np.mean(losses[-200:])) if losses else 0.0

    print("Training complete")
    print(f"Model type: {args.model_type}")
    print(f"Train split: rows [0, {split.train_end}) | Eval split: rows [{split.eval_start}, {split.eval_end}]")
    print(f"Normalization stats: {norm_stats_path}")
    if args.model_type != "dqn":
        print(f"Vector envs: {args.n_envs} ({args.vec_env_type})")
    print(f"Model saved to: {model_path}")
    print(f"Curve saved to: {plot_path}")
    print(f"Recent avg reward (last 20): {avg_reward:.6f}")
    print(f"Recent avg end value (last 20): {avg_end_value:.2f}")
    print(f"Recent avg loss (last 200 updates): {avg_loss:.6f}")


if __name__ == "__main__":
    main()
