"""
OpenMP-accelerated classic AI baseline policies (Expectimax Smart, Priority Heuristic, Random).
All scale-invariant so they operate seamlessly from 2 up to Googol (2^333 > 10^100).
"""

from __future__ import annotations

import ctypes
from typing import Any

from env.game2048 import VectorGoogol2048Env


class _CBaselineAgent:
    policy_type: int = 0
    name: str = "baseline"
    label: str = "Baseline"

    def __init__(self):
        self.total_steps = 0

    def on_env_resize(self, num_envs: int) -> None:
        pass

    def reset_episode_state(self, env_idx: int | None = None) -> None:
        pass

    def run_k_steps(self, env: VectorGoogol2048Env, k_steps: int = 1) -> tuple[list[dict[str, Any]], float]:
        k_steps = max(1, int(k_steps))
        env.lib.baseline_run_k_steps(
            env.num_envs,
            k_steps,
            ctypes.c_int(self.policy_type),
            env.boards.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            env.spawn_floors.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            env.scores.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            env.episode_steps.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            env.episode_ids.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            env.episode_rel_returns.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            ctypes.c_int(env.prog_mode),
            ctypes.c_int(env.gen_mode),
            env.rng_states.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
            env.max_ep_out,
            env._ep_count.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            env._ep_env.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            env._ep_max_exp.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            env._ep_score.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            env._ep_steps.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            env._ep_rel_ret.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        )
        self.total_steps += env.num_envs * k_steps
        return env.collect_ep_buffer(), 0.0

    def step_parallel(self, env: VectorGoogol2048Env) -> tuple[list[dict[str, Any]], float]:
        return self.run_k_steps(env, k_steps=1)

    def metrics(self) -> dict[str, Any]:
        return {"agent": self.name, "total_steps": self.total_steps, "loss": 0.0, "epsilon": 0.0, "lr": 0.0}


class ExpectimaxAgent(_CBaselineAgent):
    policy_type = 2
    name = "smart"
    label = "Smart (Expectimax)"


class PriorityAgent(_CBaselineAgent):
    policy_type = 1
    name = "priority"
    label = "Priority-based Heuristic"


class RandomAgent(_CBaselineAgent):
    policy_type = 0
    name = "random"
    label = "Random"

    def metrics(self) -> dict[str, Any]:
        return {"agent": self.name, "total_steps": self.total_steps, "loss": 0.0, "epsilon": 1.0, "lr": 0.0}
