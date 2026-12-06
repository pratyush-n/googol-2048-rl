"""
OpenMP Hybrid 4-Tuple + 5-Tuple Temporal Coherence TD(0) Afterstate RL Agent.

- 4x 4-tuples + 4x 5-tuples with 8x dihedral symmetry (4,456,448 weights, ~17 MB)
- Temporal Coherence (TC) adaptive per-weight learning rate (Jaśkowski 2018)
- Multi-step pure-C OpenMP execution across 128..256+ parallel arenas
- Optional 2-ply Expectimax lookahead using the learned value function for massive tile leaps!
"""

from __future__ import annotations

import ctypes
from pathlib import Path
from typing import Any

import numpy as np

from env.game2048 import VectorGoogol2048Env, load_fast_lib


class NTupleTDAgent:
    name = "rl_ntuple"
    label = "RL: 5-Tuple TC-TD(0)"

    def __init__(
        self,
        num_envs: int = 128,
        alpha: float = 0.14,
        eps_start: float = 0.03,
        eps_min: float = 0.0005,
        decay_steps: int = 10_000_000,
        lookahead: int = 1,
    ):
        lib = load_fast_lib()
        self.total_weights = int(lib.get_ntuple_total_weights())
        self.alpha = alpha
        self.eps_start = eps_start
        self.eps_min = eps_min
        self.decay_steps = decay_steps
        self.lookahead = int(lookahead)

        self.weights = np.zeros(self.total_weights, dtype=np.float32)
        self.tc_e = np.zeros(self.total_weights, dtype=np.float32)
        self.tc_a = np.zeros(self.total_weights, dtype=np.float32)

        self.total_steps = 0
        self.last_td_error = 0.0
        self.train_enabled = True

        self._resize_buffers(num_envs)

    def _resize_buffers(self, num_envs: int) -> None:
        self.num_envs = num_envs
        self.prev_afterstates = np.zeros((num_envs, 16), dtype=np.uint16)
        self.prev_floors = np.ones(num_envs, dtype=np.uint16)
        self.has_prev = np.zeros(num_envs, dtype=np.uint8)

    def on_env_resize(self, num_envs: int) -> None:
        self._resize_buffers(num_envs)

    def reset_episode_state(self, env_idx: int | None = None) -> None:
        if env_idx is None:
            self.has_prev[:] = 0
        else:
            self.has_prev[env_idx] = 0

    def reset_weights(self) -> None:
        self.weights.fill(0.0)
        self.tc_e.fill(0.0)
        self.tc_a.fill(0.0)
        self.total_steps = 0
        self.last_td_error = 0.0
        self.has_prev[:] = 0

    @property
    def current_epsilon(self) -> float:
        if not self.train_enabled or self.lookahead >= 2:
            return 0.0
        frac = min(1.0, self.total_steps / max(1, self.decay_steps))
        return self.eps_start * (1.0 - frac) + self.eps_min * frac

    def run_k_steps(self, env: VectorGoogol2048Env, k_steps: int = 1) -> tuple[list[dict[str, Any]], float]:
        """Run `k_steps` consecutive steps across all parallel arenas inside OpenMP C!"""
        if env.num_envs != self.num_envs:
            self._resize_buffers(env.num_envs)

        k_steps = max(1, int(k_steps))
        eps = float(self.current_epsilon)

        td_err = env.lib.ntuple_run_k_steps(
            env.num_envs,
            k_steps,
            self.weights.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            self.tc_e.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            self.tc_a.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            env.boards.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            env.spawn_floors.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            env.scores.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            env.episode_steps.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            env.episode_ids.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            env.episode_rel_returns.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            self.prev_afterstates.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            self.prev_floors.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            self.has_prev.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            ctypes.c_float(self.alpha),
            ctypes.c_float(eps),
            ctypes.c_int(1 if self.train_enabled else 0),
            ctypes.c_int(self.lookahead),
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
        self.last_td_error = float(td_err)
        return env.collect_ep_buffer(), self.last_td_error

    def step_parallel(self, env: VectorGoogol2048Env) -> tuple[list[dict[str, Any]], float]:
        return self.run_k_steps(env, k_steps=1)

    def metrics(self) -> dict[str, Any]:
        return {
            "agent": self.name,
            "total_steps": self.total_steps,
            "loss": round(self.last_td_error, 2),
            "epsilon": round(self.current_epsilon, 4),
            "lr": round(self.alpha, 4),
            "lookahead": self.lookahead,
            "train_enabled": self.train_enabled,
        }

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path,
            weights=self.weights,
            tc_e=self.tc_e,
            tc_a=self.tc_a,
            total_steps=np.int64(self.total_steps),
        )

    def load(self, path: Path) -> bool:
        if not path.exists():
            return False
        data = np.load(path)
        w = data["weights"]
        if w.shape == self.weights.shape:
            self.weights[:] = w.astype(np.float32)
            if "tc_e" in data and data["tc_e"].shape == self.tc_e.shape:
                self.tc_e[:] = data["tc_e"].astype(np.float32)
                self.tc_a[:] = data["tc_a"].astype(np.float32)
            else:
                self.tc_e.fill(0.0)
                self.tc_a.fill(0.0)
            self.total_steps = int(data["total_steps"]) if "total_steps" in data else 0
            self.has_prev[:] = 0
            return True
        return False
