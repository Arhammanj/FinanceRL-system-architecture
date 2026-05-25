from dataclasses import dataclass


@dataclass
class TradingConfig:
    window_size: int = 30
    initial_cash: float = 10000.0

    fee_bps: float = 10.0
    spread_bps: float = 4.0
    slippage_bps: float = 3.0

    drawdown_penalty: float = 0.08
    cost_penalty: float = 1.0
    max_episode_steps: int = 512

    max_exposure_ratio: float = 0.9
    max_leverage: float = 1.0
    stop_loss_drawdown: float = 0.2
    capital_floor_pct: float = 0.75

    learning_rate: float = 1e-3
    gamma: float = 0.99
    batch_size: int = 128
    replay_size: int = 100_000
    min_replay_size: int = 2_000

    epsilon_start: float = 1.0
    epsilon_end: float = 0.03
    epsilon_decay: float = 0.9995

    hidden_size: int = 256
    target_update_steps: int = 500

    episodes: int = 120
    synthetic_steps: int = 12_000
    seed: int = 42
