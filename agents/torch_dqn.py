"""
PyTorch Deep RL Afterstate Value Network (Double-DQN style) for Googol-2048.

Optimized for 128+ parallel CPU arenas:
- Scale-invariant 16-channel one-hot input (16, 4, 4) encoding relative exponents 0..15.
- Multi-kernel spatial conv branches: 2x2 blocks, 1x4 rows, 4x1 columns (neural N-tuples!).
- Predicts V(afterstate) with multiple batched AdamW gradient steps per parallel rollout.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from env.game2048 import VectorGoogol2048Env


def encode_relative_boards(boards: np.ndarray, floors: np.ndarray) -> np.ndarray:
    nonzero = boards > 0
    rel = boards.astype(np.int32) - floors[..., None].astype(np.int32) + 1
    rel = np.clip(rel, 1, 15)
    return np.where(nonzero, rel, 0).astype(np.uint8)


class AfterstateValueNet(nn.Module):
    def __init__(self, num_channels: int = 16):
        super().__init__()
        self.num_channels = num_channels
        self.conv_2x2 = nn.Conv2d(num_channels, 32, kernel_size=2)
        self.conv_row = nn.Conv2d(num_channels, 32, kernel_size=(1, 4))
        self.conv_col = nn.Conv2d(num_channels, 32, kernel_size=(4, 1))

        flat_dim = 32 * 9 + 32 * 4 + 32 * 4  # 544
        self.head = nn.Sequential(
            nn.Linear(flat_dim, 192),
            nn.ReLU(),
            nn.Linear(192, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
        )

    def forward(self, rel_boards: torch.Tensor) -> torch.Tensor:
        x = F.one_hot(rel_boards, num_classes=self.num_channels).float()
        x = x.view(-1, 4, 4, self.num_channels).permute(0, 3, 1, 2).contiguous()

        b1 = F.relu(self.conv_2x2(x)).flatten(1)
        b2 = F.relu(self.conv_row(x)).flatten(1)
        b3 = F.relu(self.conv_col(x)).flatten(1)

        return self.head(torch.cat([b1, b2, b3], dim=1)).squeeze(-1)


class AfterstateReplayBuffer:
    def __init__(self, capacity: int = 120_000):
        self.capacity = capacity
        self.prev_s = np.zeros((capacity, 16), dtype=np.uint8)
        self.next_s = np.zeros((capacity, 16), dtype=np.uint8)
        self.rewards = np.zeros(capacity, dtype=np.float32)
        self.dones = np.zeros(capacity, dtype=np.float32)
        self.ptr = 0
        self.size = 0

    def push_batch(self, prev_s: np.ndarray, rewards: np.ndarray, next_s: np.ndarray, dones: np.ndarray) -> None:
        n = len(rewards)
        if n == 0:
            return
        idx = (np.arange(n) + self.ptr) % self.capacity
        self.prev_s[idx] = prev_s
        self.rewards[idx] = rewards
        self.next_s[idx] = next_s
        self.dones[idx] = dones
        self.ptr = (self.ptr + n) % self.capacity
        self.size = min(self.capacity, self.size + n)

    def sample(self, batch_size: int):
        idx = np.random.randint(0, self.size, size=batch_size)
        return self.prev_s[idx], self.rewards[idx], self.next_s[idx], self.dones[idx]


class TorchAfterstateDQNAgent:
    name = "rl_torch_dqn"
    label = "RL: PyTorch Deep DQN"

    def __init__(
        self,
        num_envs: int = 128,
        lr: float = 8e-4,
        gamma: float = 0.99,
        tau: float = 0.015,
        batch_size: int = 256,
        replay_capacity: int = 120_000,
        eps_start: float = 0.12,
        eps_min: float = 0.005,
        eps_decay_steps: int = 400_000,
    ):
        torch.set_num_threads(6)
        self.device = torch.device("cpu")
        self.gamma = gamma
        self.tau = tau
        self.batch_size = batch_size
        self.lr = lr
        self.eps_start = eps_start
        self.eps_min = eps_min
        self.eps_decay_steps = eps_decay_steps

        self.online_net = AfterstateValueNet().to(self.device)
        self.target_net = AfterstateValueNet().to(self.device)
        self.target_net.load_state_dict(self.online_net.state_dict())
        self.target_net.eval()

        self.optimizer = torch.optim.AdamW(self.online_net.parameters(), lr=lr, weight_decay=1e-5)
        self.replay = AfterstateReplayBuffer(capacity=replay_capacity)

        self.total_steps = 0
        self.grad_updates = 0
        self.last_loss = 0.0
        self.train_enabled = True

        self._resize_buffers(num_envs)

    def _resize_buffers(self, num_envs: int) -> None:
        self.num_envs = num_envs
        self.prev_after_rel = np.zeros((num_envs, 16), dtype=np.uint8)
        self.has_prev = np.zeros(num_envs, dtype=bool)

    def on_env_resize(self, num_envs: int) -> None:
        self._resize_buffers(num_envs)

    def reset_episode_state(self, env_idx: int | None = None) -> None:
        if env_idx is None:
            self.has_prev[:] = False
        else:
            self.has_prev[env_idx] = False

    def reset_weights(self) -> None:
        self.online_net = AfterstateValueNet().to(self.device)
        self.target_net = AfterstateValueNet().to(self.device)
        self.target_net.load_state_dict(self.online_net.state_dict())
        self.target_net.eval()
        self.optimizer = torch.optim.AdamW(self.online_net.parameters(), lr=self.lr, weight_decay=1e-5)
        self.replay = AfterstateReplayBuffer(capacity=self.replay.capacity)
        self.total_steps = 0
        self.grad_updates = 0
        self.last_loss = 0.0
        self.has_prev[:] = False

    @property
    def current_epsilon(self) -> float:
        if not self.train_enabled:
            return 0.0
        frac = min(1.0, self.total_steps / max(1, self.eps_decay_steps))
        return self.eps_start * (1.0 - frac) + self.eps_min * frac

    def _train_minibatches(self, n_updates: int = 2) -> float:
        if self.replay.size < self.batch_size * 2:
            return self.last_loss

        loss_val = self.last_loss
        for _ in range(n_updates):
            prev_s, rewards, next_s, dones = self.replay.sample(self.batch_size)
            prev_t = torch.from_numpy(prev_s).long().to(self.device)
            next_t = torch.from_numpy(next_s).long().to(self.device)
            rew_t = torch.from_numpy(rewards).float().to(self.device)
            done_t = torch.from_numpy(dones).float().to(self.device)

            scaled_rew = torch.log1p(torch.clamp(rew_t, min=0.0))

            pred_v = self.online_net(prev_t)
            with torch.no_grad():
                next_v = self.target_net(next_t)
                target_v = scaled_rew + (1.0 - done_t) * self.gamma * next_v

            loss = F.smooth_l1_loss(pred_v, target_v)
            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.online_net.parameters(), 5.0)
            self.optimizer.step()

            with torch.no_grad():
                for p_targ, p_on in zip(self.target_net.parameters(), self.online_net.parameters()):
                    p_targ.data.mul_(1.0 - self.tau).add_(self.tau * p_on.data)

            self.grad_updates += 1
            loss_val = float(loss.item())

        self.last_loss = loss_val
        return loss_val

    def run_k_steps(self, env: VectorGoogol2048Env, k_steps: int = 1) -> tuple[list[dict[str, Any]], float]:
        all_finished: list[dict[str, Any]] = []
        loss = self.last_loss
        for _ in range(max(1, int(k_steps))):
            fin, loss = self.step_parallel(env)
            all_finished.extend(fin)
        return all_finished, loss

    def step_parallel(self, env: VectorGoogol2048Env) -> tuple[list[dict[str, Any]], float]:
        if env.num_envs != self.num_envs:
            self._resize_buffers(env.num_envs)

        N = env.num_envs
        afterstates, after_floors, legal_mask, rel_rewards = env.get_afterstates()
        rel_after = encode_relative_boards(afterstates, after_floors)

        with torch.no_grad():
            flat = torch.from_numpy(rel_after.reshape(N * 4, 16)).long().to(self.device)
            vals = self.online_net(flat).cpu().numpy().reshape(N, 4)

        scaled_r = np.log1p(np.maximum(rel_rewards, 0.0))
        q_vals = scaled_r + self.gamma * vals
        q_vals = np.where(legal_mask > 0, q_vals, -1e9)
        best_actions = np.argmax(q_vals, axis=1).astype(np.int32)

        if self.train_enabled and np.any(self.has_prev):
            valid_idx = np.where(self.has_prev)[0]
            ba = best_actions[valid_idx]
            is_leg = legal_mask[valid_idx, ba] > 0
            next_s = np.where(is_leg[:, None], rel_after[valid_idx, ba], self.prev_after_rel[valid_idx])
            rews = np.where(is_leg, rel_rewards[valid_idx, ba], 0.0).astype(np.float32)
            dones_arr = (~is_leg).astype(np.float32)
            self.replay.push_batch(self.prev_after_rel[valid_idx], rews, next_s, dones_arr)

        actions = best_actions.copy()
        eps = self.current_epsilon
        if eps > 0.0:
            rand_mask = np.random.random(N) < eps
            for i in np.where(rand_mask)[0]:
                legal = np.where(legal_mask[i] > 0)[0]
                if len(legal) > 0:
                    actions[i] = int(np.random.choice(legal))

        leg_chosen = legal_mask[np.arange(N), actions] > 0
        self.prev_after_rel[leg_chosen] = rel_after[np.arange(N)[leg_chosen], actions[leg_chosen]]
        self.has_prev[leg_chosen] = True

        _, _, dones, _, finished = env.step(actions, auto_reset=True)

        if self.train_enabled and np.any(dones):
            term_idx = np.where((dones > 0) & self.has_prev)[0]
            if len(term_idx) > 0:
                self.replay.push_batch(
                    self.prev_after_rel[term_idx],
                    np.zeros(len(term_idx), dtype=np.float32),
                    self.prev_after_rel[term_idx],
                    np.ones(len(term_idx), dtype=np.float32),
                )
            self.has_prev[dones > 0] = False

        self.total_steps += N
        loss = self.last_loss
        if self.train_enabled:
            loss = self._train_minibatches(n_updates=2 if N >= 64 else 1)

        return finished, loss

    def metrics(self) -> dict[str, Any]:
        return {
            "agent": self.name,
            "total_steps": self.total_steps,
            "grad_updates": self.grad_updates,
            "replay_size": self.replay.size,
            "loss": round(self.last_loss, 4),
            "epsilon": round(self.current_epsilon, 4),
            "lr": self.lr,
            "train_enabled": self.train_enabled,
        }

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "online_net": self.online_net.state_dict(),
                "target_net": self.target_net.state_dict(),
                "optimizer": self.optimizer.state_dict(),
                "total_steps": self.total_steps,
                "grad_updates": self.grad_updates,
            },
            path,
        )

    def load(self, path: Path) -> bool:
        if not path.exists():
            return False
        ckpt = torch.load(path, map_location=self.device, weights_only=True)
        self.online_net.load_state_dict(ckpt["online_net"])
        self.target_net.load_state_dict(ckpt["target_net"])
        if "optimizer" in ckpt:
            self.optimizer.load_state_dict(ckpt["optimizer"])
        self.total_steps = int(ckpt.get("total_steps", 0))
        self.grad_updates = int(ckpt.get("grad_updates", 0))
        self.has_prev[:] = False
        return True
