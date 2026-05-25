from __future__ import annotations

from dataclasses import dataclass
import importlib
from typing import Any

import numpy as np

from finance_rl.agent import DQNAgent, DQNHyperParams
from finance_rl.config import TradingConfig


@dataclass
class LoadedPolicy:
    model_type: str
    policy: Any
    recurrent_state: Any = None
    episode_start: np.ndarray | None = None

    def predict(self, obs: np.ndarray):
        if self.model_type == "dqn":
            return int(self.policy.act(obs, greedy=True))

        if self.model_type == "lstm_ppo":
            action, self.recurrent_state = self.policy.predict(
                obs,
                state=self.recurrent_state,
                episode_start=self.episode_start,
                deterministic=True,
            )
            self.episode_start = np.array([False], dtype=bool)
            return action

        action, _ = self.policy.predict(obs, deterministic=True)
        return action


def load_policy(
    model_type: str,
    model_path: str,
    state_dim: int,
    action_dim: int,
    device: str,
    cfg: TradingConfig,
) -> LoadedPolicy:
    model_type = model_type.lower()

    if model_type == "dqn":
        hp = DQNHyperParams(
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
        agent = DQNAgent(state_dim=state_dim, action_dim=action_dim, device=device, hparams=hp)
        agent.load(model_path)
        return LoadedPolicy(model_type="dqn", policy=agent)

    if model_type == "ppo":
        sb3 = importlib.import_module("stable_baselines3")
        PPO = getattr(sb3, "PPO")

        model = PPO.load(model_path, device=device)
        return LoadedPolicy(model_type="ppo", policy=model)

    if model_type == "sac":
        sb3 = importlib.import_module("stable_baselines3")
        SAC = getattr(sb3, "SAC")

        model = SAC.load(model_path, device=device)
        return LoadedPolicy(model_type="sac", policy=model)

    if model_type == "lstm_ppo":
        sb3_contrib = importlib.import_module("sb3_contrib")
        RecurrentPPO = getattr(sb3_contrib, "RecurrentPPO")

        model = RecurrentPPO.load(model_path, device=device)
        return LoadedPolicy(
            model_type="lstm_ppo",
            policy=model,
            recurrent_state=None,
            episode_start=np.array([True], dtype=bool),
        )

    raise ValueError(f"Unsupported model_type: {model_type}")
