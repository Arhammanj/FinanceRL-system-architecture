from __future__ import annotations

import random
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from .replay_buffer import ReplayBuffer


class QNetwork(nn.Module):
    def __init__(self, state_dim: int, action_dim: int, hidden_size: int = 256) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, action_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


@dataclass
class DQNHyperParams:
    learning_rate: float = 1e-3
    gamma: float = 0.99
    batch_size: int = 128
    replay_size: int = 100_000
    min_replay_size: int = 2_000
    epsilon_start: float = 1.0
    epsilon_end: float = 0.03
    epsilon_decay: float = 0.9995
    hidden_size: int = 256
    use_double_dqn: bool = True


class DQNAgent:
    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        device: str = "cpu",
        hparams: DQNHyperParams | None = None,
    ) -> None:
        self.device = torch.device(device)
        self.action_dim = action_dim
        self.hp = hparams or DQNHyperParams()

        self.q_net = QNetwork(state_dim, action_dim, self.hp.hidden_size).to(self.device)
        self.target_q_net = QNetwork(state_dim, action_dim, self.hp.hidden_size).to(self.device)
        self.target_q_net.load_state_dict(self.q_net.state_dict())
        self.target_q_net.eval()

        self.optimizer = optim.Adam(self.q_net.parameters(), lr=self.hp.learning_rate)
        self.loss_fn = nn.SmoothL1Loss()
        self.replay = ReplayBuffer(capacity=self.hp.replay_size)

        self.epsilon = self.hp.epsilon_start

    def act(self, state: np.ndarray, greedy: bool = False) -> int:
        if (not greedy) and random.random() < self.epsilon:
            return random.randrange(self.action_dim)

        state_t = torch.tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
        with torch.no_grad():
            q_values = self.q_net(state_t)
        return int(torch.argmax(q_values, dim=1).item())

    def remember(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        done: bool,
    ) -> None:
        self.replay.push(state, action, reward, next_state, done)

    def train_step(self) -> float | None:
        if len(self.replay) < self.hp.min_replay_size:
            return None

        states, actions, rewards, next_states, dones = self.replay.sample(self.hp.batch_size)

        states_t = torch.tensor(states, dtype=torch.float32, device=self.device)
        actions_t = torch.tensor(actions, dtype=torch.int64, device=self.device).unsqueeze(1)
        rewards_t = torch.tensor(rewards, dtype=torch.float32, device=self.device).unsqueeze(1)
        next_states_t = torch.tensor(next_states, dtype=torch.float32, device=self.device)
        dones_t = torch.tensor(dones, dtype=torch.float32, device=self.device).unsqueeze(1)

        q_values = self.q_net(states_t).gather(1, actions_t)
        with torch.no_grad():
            if self.hp.use_double_dqn:
                next_actions = self.q_net(next_states_t).argmax(dim=1, keepdim=True)
                next_q = self.target_q_net(next_states_t).gather(1, next_actions)
            else:
                next_q = self.target_q_net(next_states_t).max(dim=1, keepdim=True).values
            target = rewards_t + (1.0 - dones_t) * self.hp.gamma * next_q

        loss = self.loss_fn(q_values, target)

        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.q_net.parameters(), max_norm=5.0)
        self.optimizer.step()

        self.epsilon = max(self.hp.epsilon_end, self.epsilon * self.hp.epsilon_decay)
        return float(loss.item())

    def update_target(self) -> None:
        self.target_q_net.load_state_dict(self.q_net.state_dict())

    def save(self, path: str) -> None:
        torch.save(
            {
                "q_net": self.q_net.state_dict(),
                "target_q_net": self.target_q_net.state_dict(),
                "epsilon": self.epsilon,
            },
            path,
        )

    def load(self, path: str) -> None:
        state = torch.load(path, map_location=self.device)
        self.q_net.load_state_dict(state["q_net"])
        self.target_q_net.load_state_dict(state["target_q_net"])
        self.epsilon = float(state.get("epsilon", self.hp.epsilon_end))
