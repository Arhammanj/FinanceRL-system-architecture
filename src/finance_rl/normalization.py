from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import gymnasium as gym
import numpy as np


@dataclass
class RunningStats:
    mean: np.ndarray
    var: np.ndarray
    count: float


class RunningObservationNormalizer:
    """Online feature normalizer for non-VecEnv agents such as DQN."""

    def __init__(self, obs_shape: tuple[int, ...], clip_obs: float = 10.0, epsilon: float = 1e-8):
        self.obs_shape = obs_shape
        self.clip_obs = float(clip_obs)
        self.epsilon = float(epsilon)
        self.mean = np.zeros(obs_shape, dtype=np.float64)
        self.m2 = np.zeros(obs_shape, dtype=np.float64)
        self.count = 0.0

    def update(self, obs: np.ndarray) -> None:
        obs = np.asarray(obs, dtype=np.float64)
        if obs.shape != self.obs_shape:
            obs = obs.reshape(self.obs_shape)

        self.count += 1.0
        delta = obs - self.mean
        self.mean += delta / self.count
        delta2 = obs - self.mean
        self.m2 += delta * delta2

    @property
    def std(self) -> np.ndarray:
        if self.count < 2.0:
            return np.ones(self.obs_shape, dtype=np.float64)
        return np.sqrt(self.m2 / max(self.count - 1.0, 1.0))

    def normalize(self, obs: np.ndarray) -> np.ndarray:
        obs = np.asarray(obs, dtype=np.float32)
        normalized = (obs - self.mean.astype(np.float32)) / (self.std.astype(np.float32) + self.epsilon)
        return np.clip(normalized, -self.clip_obs, self.clip_obs).astype(np.float32)

    def state_dict(self) -> dict[str, object]:
        return {
            "mean": self.mean.tolist(),
            "m2": self.m2.tolist(),
            "count": self.count,
            "obs_shape": list(self.obs_shape),
            "clip_obs": self.clip_obs,
            "epsilon": self.epsilon,
        }

    @classmethod
    def from_state_dict(cls, state: dict[str, object]) -> "RunningObservationNormalizer":
        obs_shape = tuple(int(x) for x in state["obs_shape"])
        normalizer = cls(
            obs_shape=obs_shape,
            clip_obs=float(state.get("clip_obs", 10.0)),
            epsilon=float(state.get("epsilon", 1e-8)),
        )
        normalizer.mean = np.asarray(state["mean"], dtype=np.float64)
        normalizer.m2 = np.asarray(state.get("m2", np.zeros(obs_shape, dtype=np.float64)), dtype=np.float64)
        normalizer.count = float(state["count"])
        return normalizer

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.state_dict(), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "RunningObservationNormalizer":
        state = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_state_dict(state)


class NormalizedObservationWrapper(gym.ObservationWrapper):
    def __init__(self, env: gym.Env, normalizer: RunningObservationNormalizer | None = None, update_stats: bool = True):
        super().__init__(env)
        self.normalizer = normalizer or RunningObservationNormalizer(env.observation_space.shape)
        self.update_stats = update_stats
        clip = self.normalizer.clip_obs
        self.observation_space = gym.spaces.Box(
            low=-clip,
            high=clip,
            shape=env.observation_space.shape,
            dtype=np.float32,
        )

    def observation(self, observation):
        obs = np.asarray(observation, dtype=np.float32)
        if self.update_stats:
            self.normalizer.update(obs)
        return self.normalizer.normalize(obs)

    def save(self, path: str | Path) -> None:
        self.normalizer.save(path)

    @classmethod
    def load(cls, env: gym.Env, path: str | Path, update_stats: bool = False) -> "NormalizedObservationWrapper":
        normalizer = RunningObservationNormalizer.load(path)
        return cls(env=env, normalizer=normalizer, update_stats=update_stats)
