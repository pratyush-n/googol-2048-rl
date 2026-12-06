"""
Built-in classic AI baseline policies (Expectimax Smart, Priority Heuristic, Random).
All scale-invariant so they operate seamlessly from 2 up to Googol (2^333 > 10^100).
"""

from __future__ import annotations

import ctypes
from typing import Any

import numpy as np

from env.game2048 import VectorGoogol2048Env


class ExpectimaxAgent:
    name = "smart"
    label = "Smart (Expectimax)"

    def __init__(self, depth: int = 3):
        self.depth = depth
        self.total_steps = 0

    def on_env_resize(self, num_envs: int) -> None:
        pass

    def reset_episode_state(self, env_idx: int | None = None) -> None:
        pass

    def step_parallel(self, env: VectorGoogol2048Env) -> tuple[list[dict[str, Any]], float]:
        actions = np.zeros(env.num_envs, dtype=np.int32)
        env.lib.choose_expectimax_batch(
            env.num_envs,
            env.boards.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            env.spawn_floors.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            ctypes.c_int(self.depth),
            actions.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        )
        _, _, _, _, finished = env.step(actions, auto_reset=True)
        self.total_steps += env.num_envs
        return finished, 0.0

    def metrics(self) -> dict[str, Any]:
        return {"agent": self.name, "total_steps": self.total_steps, "loss": 0.0, "epsilon": 0.0, "lr": 0.0}


class PriorityAgent:
    name = "priority"
    label = "Priority-based Heuristic"

    def __init__(self):
        self.total_steps = 0

    def on_env_resize(self, num_envs: int) -> None:
        pass

    def reset_episode_state(self, env_idx: int | None = None) -> None:
        pass

    def step_parallel(self, env: VectorGoogol2048Env) -> tuple[list[dict[str, Any]], float]:
        actions = np.zeros(env.num_envs, dtype=np.int32)
        env.lib.choose_priority_batch(
            env.num_envs,
            env.boards.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            env.spawn_floors.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            actions.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        )
        _, _, _, _, finished = env.step(actions, auto_reset=True)
        self.total_steps += env.num_envs
        return finished, 0.0

    def metrics(self) -> dict[str, Any]:
        return {"agent": self.name, "total_steps": self.total_steps, "loss": 0.0, "epsilon": 0.0, "lr": 0.0}


class RandomAgent:
    name = "random"
    label = "Random"

    def __init__(self):
        self.total_steps = 0

    def on_env_resize(self, num_envs: int) -> None:
        pass

    def reset_episode_state(self, env_idx: int | None = None) -> None:
        pass

    def step_parallel(self, env: VectorGoogol2048Env) -> tuple[list[dict[str, Any]], float]:
        masks = env.get_legal_masks()
        actions = np.zeros(env.num_envs, dtype=np.int32)
        for i in range(env.num_envs):
            legal = np.where(masks[i] > 0)[0]
            actions[i] = int(np.random.choice(legal)) if len(legal) > 0 else 0
        _, _, _, _, finished = env.step(actions, auto_reset=True)
        self.total_steps += env.num_envs
        return finished, 0.0

    def metrics(self) -> dict[str, Any]:
        return {"agent": self.name, "total_steps": self.total_steps, "loss": 0.0, "epsilon": 1.0, "lr": 0.0}
