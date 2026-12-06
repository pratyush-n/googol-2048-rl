"""
Vectorized & Gymnasium-compatible Googol-2048 simulator backed by OpenMP libfast2048.so.

Every tile is stored as a uint16 exponent `e` representing 2^e (0 = empty).
- e = 1   -> 2
- e = 11  -> 2048
- e = 333 -> 2^333 ~= 1.7498e100 >= 10^100 (GOOGOL!)
Scores are accumulated in C as float64 (range up to 1.79e308, well past Googol!).
"""

from __future__ import annotations

import ctypes
import math
import subprocess
from pathlib import Path
from typing import Optional

import gymnasium as gym
import numpy as np
from gymnasium import spaces

GOOGOL_EXP = 333  # 2^333 = 1.7498005798... x 10^100 >= 10^100

PROG_CLASSIC = 0
PROG_GOOGOL_10 = 1
PROG_GOOGOL_7 = 2

GEN_RANDOM = 0
GEN_EVIL = 1

ACTION_NAMES = ("UP", "RIGHT", "DOWN", "LEFT")

_LIB: Optional[ctypes.CDLL] = None
_LOG10_2 = math.log10(2.0)


def format_tile_exp(exp: int) -> str:
    """Human-friendly compact tile label for 2^exp up to and beyond Googol (2^333)."""
    if exp <= 0:
        return ""
    if exp <= 16:
        return str(1 << exp)
    if exp == GOOGOL_EXP:
        return "1.7e100"
    log10_val = exp * _LOG10_2
    power10 = int(math.floor(log10_val))
    mantissa = 10.0 ** (log10_val - power10)
    if power10 < 15:
        val = 1 << exp
        if val < 1_000_000:
            return f"{val // 1000}K"
        if val < 1_000_000_000:
            return f"{val / 1e6:.1f}M"
        if val < 1_000_000_000_000:
            return f"{val / 1e9:.1f}B"
        return f"{val / 1e12:.1f}T"
    return f"{mantissa:.1f}e{power10}"


def format_big_int(val: float | int) -> str:
    """Format a score (int or float64 up to 1e308) cleanly up to Googol+."""
    if not math.isfinite(val) or val <= 0:
        return "0"
    if val < 1_000_000:
        return str(int(val))
    if val < 1_000_000_000:
        return f"{val / 1e6:.2f}M"
    if val < 1_000_000_000_000:
        return f"{val / 1e9:.2f}B"
    if val < 1_000_000_000_000_000:
        return f"{val / 1e12:.2f}T"
    exp10 = int(math.floor(math.log10(val)))
    mant = val / (10.0 ** exp10)
    return f"{mant:.2f}e{exp10}"


def load_fast_lib() -> ctypes.CDLL:
    """Load (and compile with OpenMP if missing/stale) the C shared library libfast2048.so."""
    global _LIB
    if _LIB is not None:
        return _LIB

    env_dir = Path(__file__).resolve().parent
    so_path = env_dir / "libfast2048.so"
    c_path = env_dir / "_fast2048.c"
    if not so_path.exists() or so_path.stat().st_mtime < c_path.stat().st_mtime:
        subprocess.run(
            ["gcc", "-O3", "-march=native", "-fopenmp", "-shared", "-fPIC", str(c_path), "-o", str(so_path), "-lm"],
            check=True,
        )

    lib = ctypes.CDLL(str(so_path))

    c_u16_p = ctypes.POINTER(ctypes.c_uint16)
    c_u8_p = ctypes.POINTER(ctypes.c_uint8)
    c_u64_p = ctypes.POINTER(ctypes.c_uint64)
    c_i32_p = ctypes.POINTER(ctypes.c_int32)
    c_i64_p = ctypes.POINTER(ctypes.c_int64)
    c_f32_p = ctypes.POINTER(ctypes.c_float)
    c_f64_p = ctypes.POINTER(ctypes.c_double)

    lib.init_symmetries.argtypes = []
    lib.init_symmetries.restype = None

    lib.get_ntuple_total_weights.argtypes = []
    lib.get_ntuple_total_weights.restype = ctypes.c_int

    lib.reset_board.argtypes = [c_u16_p, c_u16_p, ctypes.c_int, ctypes.c_int, c_u64_p]
    lib.reset_board.restype = None

    lib.get_legal_moves.argtypes = [c_u16_p, c_u8_p]
    lib.get_legal_moves.restype = ctypes.c_int

    lib.step_batch.argtypes = [
        ctypes.c_int,
        c_u16_p,
        c_u16_p,
        c_i32_p,
        ctypes.c_int,
        ctypes.c_int,
        c_u64_p,
        c_u8_p,
        c_u8_p,
        c_i32_p,
        c_u16_p,
        c_f32_p,
        c_f64_p,
    ]
    lib.step_batch.restype = None

    lib.ntuple_run_k_steps.argtypes = [
        ctypes.c_int,   # n_envs
        ctypes.c_int,   # k_steps
        c_f32_p,        # weights
        c_f32_p,        # tc_e
        c_f32_p,        # tc_a
        c_u16_p,        # boards
        c_u16_p,        # spawn_floors
        c_f64_p,        # scores
        c_i64_p,        # ep_steps
        c_i64_p,        # ep_ids
        c_f64_p,        # ep_rel_returns
        c_u16_p,        # prev_afterstates
        c_u16_p,        # prev_floors
        c_u8_p,         # has_prev
        ctypes.c_float, # alpha
        ctypes.c_float, # epsilon
        ctypes.c_int,   # train_enabled
        ctypes.c_int,   # lookahead
        ctypes.c_int,   # prog_mode
        ctypes.c_int,   # gen_mode
        c_u64_p,        # rng_states
        ctypes.c_int,   # max_ep_out
        c_i32_p,        # ep_count_out
        c_i32_p,        # ep_env_out
        c_u16_p,        # ep_max_exp_out
        c_f64_p,        # ep_score_out
        c_i64_p,        # ep_steps_out
        c_f64_p,        # ep_rel_ret_out
    ]
    lib.ntuple_run_k_steps.restype = ctypes.c_float

    lib.baseline_run_k_steps.argtypes = [
        ctypes.c_int,   # n_envs
        ctypes.c_int,   # k_steps
        ctypes.c_int,   # policy_type
        c_u16_p,        # boards
        c_u16_p,        # spawn_floors
        c_f64_p,        # scores
        c_i64_p,        # ep_steps
        c_i64_p,        # ep_ids
        c_f64_p,        # ep_rel_returns
        ctypes.c_int,   # prog_mode
        ctypes.c_int,   # gen_mode
        c_u64_p,        # rng_states
        ctypes.c_int,   # max_ep_out
        c_i32_p,        # ep_count_out
        c_i32_p,        # ep_env_out
        c_u16_p,        # ep_max_exp_out
        c_f64_p,        # ep_score_out
        c_i64_p,        # ep_steps_out
        c_f64_p,        # ep_rel_ret_out
    ]
    lib.baseline_run_k_steps.restype = None

    lib.get_afterstates_batch.argtypes = [
        ctypes.c_int,
        c_u16_p,
        c_u16_p,
        ctypes.c_int,
        c_u16_p,
        c_u16_p,
        c_u8_p,
        c_f32_p,
    ]
    lib.get_afterstates_batch.restype = None

    lib.init_symmetries()
    _LIB = lib
    return lib


class VectorGoogol2048Env:
    """
    Parallel OpenMP-accelerated 2048 environment supporting up to 256+ simultaneous games
    with exponent representation up to 2^65534 (including Googol 2^333 > 10^100).
    """

    def __init__(
        self,
        num_envs: int = 128,
        prog_mode: int = PROG_GOOGOL_10,
        gen_mode: int = GEN_RANDOM,
        seed: int = 42,
    ):
        self.lib = load_fast_lib()
        self.num_envs = int(num_envs)
        self.prog_mode = int(prog_mode)
        self.gen_mode = int(gen_mode)

        self.boards = np.zeros((self.num_envs, 16), dtype=np.uint16)
        self.spawn_floors = np.ones(self.num_envs, dtype=np.uint16)
        self.rng_states = np.array(
            [
                np.uint64(((seed + 1) * 0x9E3779B97F4A7C15 + i * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF)
                for i in range(self.num_envs)
            ],
            dtype=np.uint64,
        )

        # C-contiguous per-env trackers (zero Python per-step loops!)
        self.scores = np.zeros(self.num_envs, dtype=np.float64)
        self.episode_steps = np.zeros(self.num_envs, dtype=np.int64)
        self.episode_ids = np.ones(self.num_envs, dtype=np.int64)
        self.episode_rel_returns = np.zeros(self.num_envs, dtype=np.float64)

        # Reusable single-step C buffers
        self._moved = np.zeros(self.num_envs, dtype=np.uint8)
        self._done = np.zeros(self.num_envs, dtype=np.uint8)
        self._merge_counts = np.zeros(self.num_envs, dtype=np.int32)
        self._merged_exps = np.zeros((self.num_envs, 8), dtype=np.uint16)
        self._rel_rewards = np.zeros(self.num_envs, dtype=np.float32)

        # Reusable multi-step episode completion buffers
        self.max_ep_out = 8192
        self._ep_count = np.zeros(1, dtype=np.int32)
        self._ep_env = np.zeros(self.max_ep_out, dtype=np.int32)
        self._ep_max_exp = np.zeros(self.max_ep_out, dtype=np.uint16)
        self._ep_score = np.zeros(self.max_ep_out, dtype=np.float64)
        self._ep_steps = np.zeros(self.max_ep_out, dtype=np.int64)
        self._ep_rel_ret = np.zeros(self.max_ep_out, dtype=np.float64)

        self.reset_all()

    def collect_ep_buffer(self) -> list[dict]:
        """Unpack C-recorded finished episodes into Python dicts."""
        n = int(self._ep_count[0])
        if n <= 0:
            return []
        out = []
        for idx in range(n):
            me = int(self._ep_max_exp[idx])
            out.append(
                {
                    "env_idx": int(self._ep_env[idx]),
                    "score": float(self._ep_score[idx]),
                    "max_exp": me,
                    "steps": int(self._ep_steps[idx]),
                    "rel_return": float(self._ep_rel_ret[idx]),
                    "reached_googol": me >= GOOGOL_EXP,
                }
            )
        return out

    def reset_env(self, idx: int) -> None:
        b_ptr = self.boards[idx].ctypes.data_as(ctypes.POINTER(ctypes.c_uint16))
        fl_ptr = self.spawn_floors[idx : idx + 1].ctypes.data_as(ctypes.POINTER(ctypes.c_uint16))
        rng_ptr = self.rng_states[idx : idx + 1].ctypes.data_as(ctypes.POINTER(ctypes.c_uint64))
        self.lib.reset_board(b_ptr, fl_ptr, self.prog_mode, self.gen_mode, rng_ptr)
        self.scores[idx] = 0.0
        self.episode_steps[idx] = 0
        self.episode_rel_returns[idx] = 0.0

    def reset_all(self) -> np.ndarray:
        for i in range(self.num_envs):
            self.reset_env(i)
            self.episode_ids[i] = 1
        return self.get_relative_obs()

    def get_relative_obs(self) -> np.ndarray:
        nonzero = self.boards > 0
        rel = self.boards.astype(np.int32) - self.spawn_floors[:, None].astype(np.int32) + 1
        rel = np.clip(rel, 1, 15)
        return np.where(nonzero, rel, 0).astype(np.int16)

    def get_legal_masks(self) -> np.ndarray:
        masks = np.zeros((self.num_envs, 4), dtype=np.uint8)
        for i in range(self.num_envs):
            b_ptr = self.boards[i].ctypes.data_as(ctypes.POINTER(ctypes.c_uint16))
            m_ptr = masks[i].ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))
            self.lib.get_legal_moves(b_ptr, m_ptr)
        return masks

    def get_afterstates(self):
        afterstates = np.zeros((self.num_envs, 4, 16), dtype=np.uint16)
        after_floors = np.zeros((self.num_envs, 4), dtype=np.uint16)
        legal_mask = np.zeros((self.num_envs, 4), dtype=np.uint8)
        rel_rewards = np.zeros((self.num_envs, 4), dtype=np.float32)

        self.lib.get_afterstates_batch(
            self.num_envs,
            self.boards.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            self.spawn_floors.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            self.prog_mode,
            afterstates.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            after_floors.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            legal_mask.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            rel_rewards.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        return afterstates, after_floors, legal_mask, rel_rewards

    def step(self, actions: np.ndarray, auto_reset: bool = True):
        acts = np.ascontiguousarray(actions, dtype=np.int32)
        self.lib.step_batch(
            self.num_envs,
            self.boards.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            self.spawn_floors.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            acts.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            self.prog_mode,
            self.gen_mode,
            self.rng_states.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
            self._moved.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            self._done.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            self._merge_counts.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            self._merged_exps.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            self._rel_rewards.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            self.scores.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        )
        self.episode_steps += 1
        self.episode_rel_returns += self._rel_rewards

        finished_episodes = []
        done_copy = self._done.copy()
        if np.any(done_copy):
            for i in np.where(done_copy > 0)[0]:
                idx = int(i)
                max_e = int(self.boards[idx].max())
                finished_episodes.append(
                    {
                        "env_idx": idx,
                        "score": float(self.scores[idx]),
                        "max_exp": max_e,
                        "steps": int(self.episode_steps[idx]),
                        "rel_return": float(self.episode_rel_returns[idx]),
                        "reached_googol": max_e >= GOOGOL_EXP,
                    }
                )
                if auto_reset:
                    self.episode_ids[idx] += 1
                    self.reset_env(idx)

        return (
            self.get_relative_obs(),
            self._rel_rewards.copy(),
            done_copy,
            self._moved.copy(),
            finished_episodes,
        )


class Googol2048GymEnv(gym.Env):
    """Standard Gymnasium single-environment wrapper for custom RL experiments."""

    metadata = {"render_modes": ["ansi"]}

    def __init__(self, prog_mode: int = PROG_GOOGOL_10, gen_mode: int = GEN_RANDOM, seed: int = 42):
        super().__init__()
        self._vec = VectorGoogol2048Env(num_envs=1, prog_mode=prog_mode, gen_mode=gen_mode, seed=seed)
        self.action_space = spaces.Discrete(4)
        self.observation_space = spaces.Box(low=0, high=15, shape=(4, 4), dtype=np.int16)

    def reset(self, *, seed: Optional[int] = None, options: Optional[dict] = None):
        super().reset(seed=seed)
        if seed is not None:
            self._vec.rng_states[0] = np.uint64(((seed + 1) * 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF)
        obs = self._vec.reset_all()[0].reshape(4, 4)
        return obs, self._info()

    def step(self, action: int):
        obs, rewards, dones, moved, _ = self._vec.step(np.array([action], dtype=np.int32), auto_reset=False)
        info = self._info()
        info["moved"] = bool(moved[0])
        return obs[0].reshape(4, 4), float(rewards[0]), bool(dones[0]), False, info

    def _info(self) -> dict:
        max_e = int(self._vec.boards[0].max())
        return {
            "score": float(self._vec.scores[0]),
            "max_exp": max_e,
            "max_tile_label": format_tile_exp(max_e),
            "spawn_floor": int(self._vec.spawn_floors[0]),
            "reached_googol": max_e >= GOOGOL_EXP,
            "legal_mask": self._vec.get_legal_masks()[0],
        }
