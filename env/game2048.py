"""
Vectorized & Gymnasium-compatible Googol-2048 simulator backed by libfast2048.so.

Every tile is stored as a uint16 exponent `e` representing 2^e (0 = empty).
- e = 1   -> 2
- e = 11  -> 2048
- e = 333 -> 2^333 ~= 1.7498e100 >= 10^100 (GOOGOL!)
Scores are tracked as exact arbitrary-precision Python ints (never overflow!).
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

_SI_SUFFIXES = [
    (100, "Googol"),
    (33, "Dc"),
    (30, "No"),
    (27, "Oc"),
    (24, "Sp"),
    (21, "Sx"),
    (18, "Qi"),
    (15, "Qa"),
    (12, "T"),
    (9, "B"),
    (6, "M"),
    (3, "K"),
]


def format_tile_exp(exp: int) -> str:
    """Human-friendly compact tile label for 2^exp up to and beyond Googol (2^333)."""
    if exp <= 0:
        return ""
    if exp <= 16:
        return str(1 << exp)  # Exact up to 65536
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


def format_big_int(val: int) -> str:
    """Format an arbitrary-precision Python integer score cleanly up to Googol+."""
    if val < 1_000_000:
        return str(val)
    if val < 1_000_000_000:
        return f"{val / 1e6:.2f}M"
    if val < 1_000_000_000_000:
        return f"{val / 1e9:.2f}B"
    if val < 1_000_000_000_000_000:
        return f"{val / 1e12:.2f}T"
    s = str(val)
    exp10 = len(s) - 1
    mant = f"{s[0]}.{s[1:3]}"
    return f"{mant}e{exp10}"


def load_fast_lib() -> ctypes.CDLL:
    """Load (and compile if missing) the C shared library libfast2048.so."""
    global _LIB
    if _LIB is not None:
        return _LIB

    env_dir = Path(__file__).resolve().parent
    so_path = env_dir / "libfast2048.so"
    c_path = env_dir / "_fast2048.c"
    if not so_path.exists() or so_path.stat().st_mtime < c_path.stat().st_mtime:
        subprocess.run(
            ["gcc", "-O3", "-march=native", "-shared", "-fPIC", str(c_path), "-o", str(so_path), "-lm"],
            check=True,
        )

    lib = ctypes.CDLL(str(so_path))

    c_u16_p = ctypes.POINTER(ctypes.c_uint16)
    c_u8_p = ctypes.POINTER(ctypes.c_uint8)
    c_u64_p = ctypes.POINTER(ctypes.c_uint64)
    c_i32_p = ctypes.POINTER(ctypes.c_int32)
    c_f32_p = ctypes.POINTER(ctypes.c_float)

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
    ]
    lib.step_batch.restype = None

    lib.choose_expectimax_batch.argtypes = [
        ctypes.c_int,
        c_u16_p,
        c_u16_p,
        ctypes.c_int,
        c_i32_p,
    ]
    lib.choose_expectimax_batch.restype = None

    lib.choose_priority_batch.argtypes = [
        ctypes.c_int,
        c_u16_p,
        c_u16_p,
        c_i32_p,
    ]
    lib.choose_priority_batch.restype = None

    lib.ntuple_train_step_batch.argtypes = [
        ctypes.c_int,
        c_f32_p,
        c_u16_p,
        c_u16_p,
        c_u16_p,
        c_u16_p,
        c_u8_p,
        ctypes.c_float,
        ctypes.c_float,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        c_u64_p,
        c_i32_p,
        c_u8_p,
        c_i32_p,
        c_u16_p,
        c_f32_p,
    ]
    lib.ntuple_train_step_batch.restype = ctypes.c_float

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

    _LIB = lib
    return lib


class VectorGoogol2048Env:
    """
    Parallel vectorized 2048 environment supporting N simultaneous games
    with exponent representation up to 2^65534 (including Googol 2^333 > 10^100).
    """

    def __init__(
        self,
        num_envs: int = 16,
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

        # Per-env Python exact arbitrary-precision scores and counters
        self.scores: list[int] = [0] * self.num_envs
        self.episode_steps = np.zeros(self.num_envs, dtype=np.int64)
        self.episode_ids = np.ones(self.num_envs, dtype=np.int64)
        self.episode_rel_returns = np.zeros(self.num_envs, dtype=np.float64)

        # Reusable C output buffers
        self._moved = np.zeros(self.num_envs, dtype=np.uint8)
        self._done = np.zeros(self.num_envs, dtype=np.uint8)
        self._merge_counts = np.zeros(self.num_envs, dtype=np.int32)
        self._merged_exps = np.zeros((self.num_envs, 8), dtype=np.uint16)
        self._rel_rewards = np.zeros(self.num_envs, dtype=np.float32)

        self.reset_all()

    def reset_env(self, idx: int) -> None:
        b_ptr = self.boards[idx].ctypes.data_as(ctypes.POINTER(ctypes.c_uint16))
        fl_ptr = self.spawn_floors[idx : idx + 1].ctypes.data_as(ctypes.POINTER(ctypes.c_uint16))
        rng_ptr = self.rng_states[idx : idx + 1].ctypes.data_as(ctypes.POINTER(ctypes.c_uint64))
        self.lib.reset_board(b_ptr, fl_ptr, self.prog_mode, self.gen_mode, rng_ptr)
        self.scores[idx] = 0
        self.episode_steps[idx] = 0
        self.episode_rel_returns[idx] = 0.0

    def reset_all(self) -> np.ndarray:
        for i in range(self.num_envs):
            self.reset_env(i)
            self.episode_ids[i] = 1
        return self.get_relative_obs()

    def get_relative_obs(self) -> np.ndarray:
        """
        Scale-invariant observation (num_envs, 16) in [0..15]:
        0 = empty, 1..15 = clamp(exp - spawn_floor + 1, 1, 15).
        Works identically whether tiles are 2..2048 or 10^95..10^100!
        """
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
        """Return (afterstates[N,4,16], after_floors[N,4], legal_mask[N,4], rel_rewards[N,4])."""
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

    def accumulate_scores(self, merge_counts: np.ndarray, merged_exps: np.ndarray, rel_rewards: np.ndarray) -> None:
        """Update exact BigInt scores & episode counters from C step output."""
        for i in range(self.num_envs):
            cnt = int(merge_counts[i])
            if cnt > 0:
                s = self.scores[i]
                row = merged_exps[i]
                for m in range(cnt):
                    s += 1 << int(row[m])
                self.scores[i] = s
            self.episode_steps[i] += 1
            self.episode_rel_returns[i] += float(rel_rewards[i])

    def step(self, actions: np.ndarray, auto_reset: bool = True):
        """Step all parallel environments simultaneously."""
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
        )
        self.accumulate_scores(self._merge_counts, self._merged_exps, self._rel_rewards)

        finished_episodes = []
        done_copy = self._done.copy()
        for i in range(self.num_envs):
            if done_copy[i]:
                max_e = int(self.boards[i].max())
                finished_episodes.append(
                    {
                        "env_idx": i,
                        "score": self.scores[i],
                        "max_exp": max_e,
                        "steps": int(self.episode_steps[i]),
                        "rel_return": float(self.episode_rel_returns[i]),
                        "reached_googol": max_e >= GOOGOL_EXP,
                    }
                )
                if auto_reset:
                    self.episode_ids[i] += 1
                    self.reset_env(i)

        return (
            self.get_relative_obs(),
            self._rel_rewards.copy(),
            done_copy,
            self._moved.copy(),
            finished_episodes,
        )


class Googol2048GymEnv(gym.Env):
    """
    Standard Gymnasium single-environment wrapper for custom RL experiments
    (e.g. Stable-Baselines3, CleanRL, custom PyTorch PPO/DQN).
    """

    metadata = {"render_modes": ["ansi"]}

    def __init__(self, prog_mode: int = PROG_GOOGOL_10, gen_mode: int = GEN_RANDOM, seed: int = 42):
        super().__init__()
        self._vec = VectorGoogol2048Env(num_envs=1, prog_mode=prog_mode, gen_mode=gen_mode, seed=seed)
        self.action_space = spaces.Discrete(4)
        # Scale-invariant 4x4 grid of relative exponents 0..15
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
            "score": self._vec.scores[0],
            "max_exp": max_e,
            "max_tile_label": format_tile_exp(max_e),
            "spawn_floor": int(self._vec.spawn_floors[0]),
            "reached_googol": max_e >= GOOGOL_EXP,
            "legal_mask": self._vec.get_legal_masks()[0],
        }
