"""
Scale-Invariant N-Tuple TD(0) Afterstate RL Agent (C-accelerated).

Uses 6 complementary 4-tuples with 8x dihedral symmetry (393,216 weights) indexed
by relative tile exponents [0..15]. Learns rapidly on CPU across parallel environments
and transfers zero-shot from 2048 all the way to Googol (2^333 > 10^100).
"""

from __future__ import annotations

import ctypes
from pathlib import Path
from typing import Any

import numpy as np

from env.game2048 import GOOGOL_EXP, VectorGoogol2048Env

NUM_TUPLES = 6
TUPLE_LUT_SIZE = 65536


class NTupleTDAgent:
    name = "rl_ntuple"
    label = "RL: N-Tuple TD(0)"

    def __init__(
        self,
        num_envs: int = 16,
        alpha_start: float = 0.08,
        alpha_min: float = 0.01,
        eps_start: float = 0.04,
        eps_min: float = 0.001,
        decay_steps: int = 2_000_000,
    ):
        self.alpha_start = alpha_start
        self.alpha_min = alpha_min
        self.eps_start = eps_start
        self.eps_min = eps_min
        self.decay_steps = decay_steps

        self.weights = np.zeros(NUM_TUPLES * TUPLE_LUT_SIZE, dtype=np.float32)
        self.total_steps = 0
        self.last_td_error = 0.0
        self.train_enabled = True

        self._resize_buffers(num_envs)

    def _resize_buffers(self, num_envs: int) -> None:
        self.num_envs = num_envs
        self.prev_afterstates = np.zeros((num_envs, 16), dtype=np.uint16)
        self.prev_floors = np.ones(num_envs, dtype=np.uint16)
        self.has_prev = np.zeros(num_envs, dtype=np.uint8)
        self._actions = np.zeros(num_envs, dtype=np.int32)
        self._done = np.zeros(num_envs, dtype=np.uint8)
        self._merge_counts = np.zeros(num_envs, dtype=np.int32)
        self._merged_exps = np.zeros((num_envs, 8), dtype=np.uint16)
        self._rel_rewards = np.zeros(num_envs, dtype=np.float32)

    def on_env_resize(self, num_envs: int) -> None:
        self._resize_buffers(num_envs)

    def reset_episode_state(self, env_idx: int | None = None) -> None:
        if env_idx is None:
            self.has_prev[:] = 0
        else:
            self.has_prev[env_idx] = 0

    def reset_weights(self) -> None:
        self.weights.fill(0.0)
        self.total_steps = 0
        self.last_td_error = 0.0
        self.has_prev[:] = 0

    @property
    def current_alpha(self) -> float:
        frac = min(1.0, self.total_steps / max(1, self.decay_steps))
        return self.alpha_start * (1.0 - frac) + self.alpha_min * frac

    @property
    def current_epsilon(self) -> float:
        if not self.train_enabled:
            return 0.0
        frac = min(1.0, self.total_steps / max(1, self.decay_steps * 0.5))
        return self.eps_start * (1.0 - frac) + self.eps_min * frac

    def step_parallel(self, env: VectorGoogol2048Env) -> tuple[list[dict[str, Any]], float]:
        """Run one parallel RL action + TD(0) update + env step across all N environments in C."""
        if env.num_envs != self.num_envs:
            self._resize_buffers(env.num_envs)

        alpha = float(self.current_alpha)
        eps = float(self.current_epsilon)

        td_err = env.lib.ntuple_train_step_batch(
            env.num_envs,
            self.weights.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            env.boards.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            env.spawn_floors.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            self.prev_afterstates.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            self.prev_floors.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            self.has_prev.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            ctypes.c_float(alpha),
            ctypes.c_float(eps),
            ctypes.c_int(1 if self.train_enabled else 0),
            ctypes.c_int(env.prog_mode),
            ctypes.c_int(env.gen_mode),
            env.rng_states.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
            self._actions.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            self._done.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            self._merge_counts.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            self._merged_exps.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            self._rel_rewards.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )

        self.total_steps += env.num_envs
        self.last_td_error = float(td_err)

        env.accumulate_scores(self._merge_counts, self._merged_exps, self._rel_rewards)

        finished = []
        for i in range(env.num_envs):
            if self._done[i]:
                max_e = int(env.boards[i].max())
                finished.append(
                    {
                        "env_idx": i,
                        "score": env.scores[i],
                        "max_exp": max_e,
                        "steps": int(env.episode_steps[i]),
                        "rel_return": float(env.episode_rel_returns[i]),
                        "reached_googol": max_e >= GOOGOL_EXP,
                    }
                )
                env.episode_ids[i] += 1
                env.reset_env(i)
                self.has_prev[i] = 0

        return finished, self.last_td_error

    def metrics(self) -> dict[str, Any]:
        return {
            "agent": self.name,
            "total_steps": self.total_steps,
            "loss": round(self.last_td_error, 3),
            "epsilon": round(self.current_epsilon, 4),
            "lr": round(self.current_alpha, 5),
            "train_enabled": self.train_enabled,
        }

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path,
            weights=self.weights,
            total_steps=np.int64(self.total_steps),
        )

    def load(self, path: Path) -> bool:
        if not path.exists():
            return False
        data = np.load(path)
        w = data["weights"]
        if w.shape == self.weights.shape:
            self.weights[:] = w.astype(np.float32)
            self.total_steps = int(data["total_steps"]) if "total_steps" in data else 0
            self.has_prev[:] = 0
            return True
        return False
