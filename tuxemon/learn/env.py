# SPDX-License-Identifier: GPL-3.0
# Copyright (c) 2014-2026 William Edwards <shadowapex@gmail.com>, Benjamin Bean <superman2k5@gmail.com>
"""Gymnasium-compatible env for Tuxemon battles.

Works with or without the gymnasium package.

    env = TuxemonLearnEnv()            in-process battle, fastest
    env = TuxemonLearnEnv(port=8870)   talk to a running learn bridge
    obs, info = env.reset(seed=1)
    obs, reward, terminated, truncated, info = env.step(action)

A custom reward: pass reward="damage", or reward=my_fn where
my_fn(prev, obs, action) -> float.
"""

from __future__ import annotations

from typing import Any

from tuxemon.learn.client import LearnClient
from tuxemon.learn.rewards import REWARDS, score
from tuxemon.learn.spaces import DISCRETE_N, VECTOR_NAMES

try:
    import numpy as np
except ImportError:  # pragma: no cover
    np = None  # type: ignore[assignment]

try:
    import gymnasium as gym
    from gymnasium import spaces as gym_spaces
except ImportError:
    gym = None
    gym_spaces = None


def _base() -> Any:
    return gym.Env if gym is not None else object


class TuxemonLearnEnv(_base()):
    metadata = {"render_modes": []}

    def __init__(
        self,
        port: int | None = None,
        task: str = "starter_duel",
        reward: Any = "win_loss",
        discrete: bool = True,
        seed: int = 1,
    ) -> None:
        self.port = port
        self.task = task
        self.discrete = discrete
        self._seed = seed
        self.reward_name = reward if isinstance(reward, str) else "custom"
        self.reward_fn = reward if callable(reward) else None
        self.client: LearnClient | None = None
        self.battle: Any = None
        self._prev: dict[str, Any] | None = None
        n = DISCRETE_N
        dim = len(VECTOR_NAMES)
        if gym_spaces is not None:
            self.observation_space = gym_spaces.Box(
                low=0.0, high=1.0, shape=(dim,), dtype="float32"
            )
            self.action_space = gym_spaces.Discrete(n)
        else:
            self.observation_space = {"shape": (dim,), "dtype": "float32"}
            self.action_space = {"n": n}

    def _vector(self, obs: dict[str, Any]) -> Any:
        values = list(obs["vector"])
        if np is not None:
            return np.asarray(values, dtype=np.float32)
        return values

    def _ensure(self) -> None:
        if self.port is not None:
            if self.client is None:
                self.client = LearnClient(port=self.port)
                self.client.hello()
            return
        if self.battle is None:
            from tuxemon.learn.battle import BattleLearn

            name = self.reward_name if self.reward_fn is None else "stay_put"
            self.battle = BattleLearn(
                task=self.task,
                reward=name if name in REWARDS else "win_loss",
            )

    def reset(
        self,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[Any, dict[str, Any]]:
        if seed is not None:
            self._seed = int(seed)
        self._ensure()
        options = options or {}
        task = options.get("task", self.task)
        reward = self.reward_name if self.reward_fn is None else "stay_put"
        if reward not in REWARDS:
            reward = "win_loss"
        if self.client:
            out = self.client.reset(seed=self._seed, task=task, reward=reward)
        else:
            out = self.battle.reset(seed=self._seed, task=task, reward=reward)
        if not out.get("ok"):
            raise RuntimeError(out.get("error", out))
        self._prev = out["obs"]
        info = dict(out.get("info") or {})
        info["obs_json"] = out["obs"]
        return self._vector(out["obs"]), info

    def step(
        self, action: Any
    ) -> tuple[Any, float, bool, bool, dict[str, Any]]:
        self._ensure()
        if np is not None and isinstance(action, np.ndarray):
            action = action.tolist()
        elif np is not None and isinstance(action, np.generic):
            action = action.item()
        if (
            self.discrete
            and isinstance(action, (list, tuple))
            and len(action) == 1
        ):
            action = int(action[0])
        if self.client:
            out = self.client.step(action)
        else:
            out = self.battle.step(action)
        if not out.get("ok"):
            raise RuntimeError(out.get("error", out))
        obs = out["obs"]
        reward = float(out["reward"])
        if self.reward_fn is not None:
            reward = float(self.reward_fn(self._prev, obs, action))
        elif self.reward_name in REWARDS and self.reward_name != (
            out.get("info") or {}
        ).get("reward"):
            reward = score(self.reward_name, self._prev or obs, obs, action)
        self._prev = obs
        info = dict(out.get("info") or {})
        info["obs_json"] = obs
        terminated = bool(out.get("done"))
        truncated = bool(out.get("truncated"))
        return self._vector(obs), reward, terminated, truncated, info

    def close(self) -> None:
        if self.client:
            self.client.close()
            self.client = None
        if self.battle is not None:
            self.battle.close()
        self.battle = None
