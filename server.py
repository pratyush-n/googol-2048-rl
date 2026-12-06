"""
FastAPI + WebSocket Live Parallel Googol-2048 RL Training & Visualization Server.
Supports 16..256 OpenMP-accelerated parallel arenas, Hyper speed, 5-tuple TC-TD RL,
RL 2-ply Expectimax lookahead, PyTorch Deep DQN, and +1M-step Turbo Boost!
"""

from __future__ import annotations

import asyncio
import json
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np
import uvicorn
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from agents import (
    ExpectimaxAgent,
    NTupleTDAgent,
    PriorityAgent,
    RandomAgent,
    TorchAfterstateDQNAgent,
)
from env.game2048 import (
    GEN_EVIL,
    GEN_RANDOM,
    GOOGOL_EXP,
    PROG_CLASSIC,
    PROG_GOOGOL_10,
    PROG_GOOGOL_7,
    VectorGoogol2048Env,
    format_big_int,
    format_tile_exp,
)

BASE_DIR = Path(__file__).resolve().parent
WEB_DIR = BASE_DIR / "web"
CKPT_DIR = BASE_DIR / "checkpoints"
CKPT_DIR.mkdir(exist_ok=True)

PROG_MAP = {
    "classic": PROG_CLASSIC,
    "googol_10": PROG_GOOGOL_10,
    "googol_7": PROG_GOOGOL_7,
}
GEN_MAP = {
    "random": GEN_RANDOM,
    "evil": GEN_EVIL,
}


class SimulationHub:
    """Thread-safe controller owning up to 256 parallel 2048 arenas and OpenMP RL trainers."""

    def __init__(self, num_envs: int = 128):
        self.lock = threading.RLock()
        self.num_envs = num_envs
        self.prog_mode_name = "googol_10"
        self.gen_mode_name = "random"
        self.speed = "hyper"  # slow | fast | full | hyper
        self.mode = "rl_ntuple"
        self.paused = False
        self.auto_best_spotlight = True
        self.selected_env = 0
        self.turbo_steps_remaining = 0
        self.status_message = f"Hyper OpenMP RL active across {num_envs} parallel arenas!"

        self.env = VectorGoogol2048Env(
            num_envs=self.num_envs,
            prog_mode=PROG_MAP[self.prog_mode_name],
            gen_mode=GEN_MAP[self.gen_mode_name],
            seed=42,
        )

        self.agents: dict[str, Any] = {
            "rl_ntuple": NTupleTDAgent(num_envs=self.num_envs),
            "rl_torch_dqn": TorchAfterstateDQNAgent(num_envs=self.num_envs),
            "smart": ExpectimaxAgent(),
            "priority": PriorityAgent(),
            "random": RandomAgent(),
        }

        # Global live stats
        self.best_score: float = 0.0
        self.best_exp: int = 0
        self.googol_hits: int = 0
        self.total_episodes: int = 0
        self.total_moves: int = 0
        self.highest_tile_counts: dict[int, int] = {}

        # Rolling episode stats for telemetry charts
        self.recent_max_exps: deque[int] = deque(maxlen=150)
        self.recent_rel_returns: deque[float] = deque(maxlen=150)
        self.recent_losses: deque[float] = deque(maxlen=80)
        self.chart_history: deque[dict[str, Any]] = deque(maxlen=260)

        self._last_rate_time = time.perf_counter()
        self._last_rate_moves = 0
        self.steps_per_sec: float = 0.0
        self._last_chart_time = time.perf_counter()

        self._running = True
        self._thread = threading.Thread(target=self._loop, daemon=True, name="sim-loop")
        self._thread.start()

    def stop(self) -> None:
        self._running = False

    def _record_finished(self, finished: list[dict[str, Any]], loss: float) -> None:
        if loss > 0:
            self.recent_losses.append(loss)
        for ep in finished:
            self.total_episodes += 1
            sc = float(ep["score"])
            me = int(ep["max_exp"])
            if sc > self.best_score:
                self.best_score = sc
            if me > self.best_exp:
                self.best_exp = me
            if ep["reached_googol"]:
                self.googol_hits += 1
            self.highest_tile_counts[me] = self.highest_tile_counts.get(me, 0) + 1
            self.recent_max_exps.append(me)
            self.recent_rel_returns.append(float(ep["rel_return"]))

        curr_max = int(self.env.boards.max())
        if curr_max > self.best_exp:
            self.best_exp = curr_max
        curr_best_s = float(self.env.scores.max())
        if curr_best_s > self.best_score:
            self.best_score = curr_best_s

    def _maybe_sample_chart(self, now: float) -> None:
        if now - self._last_chart_time < 0.45:
            return
        self._last_chart_time = now
        live_exps = self.env.boards.max(axis=1)
        avg_exp = float(np.mean(self.recent_max_exps)) if self.recent_max_exps else float(np.mean(live_exps))
        peak_exp = max(int(np.max(live_exps)), max(self.recent_max_exps) if self.recent_max_exps else 0)
        avg_ret = (
            float(np.mean(self.recent_rel_returns))
            if self.recent_rel_returns
            else float(np.mean(self.env.episode_rel_returns))
        )
        avg_loss = float(np.mean(self.recent_losses)) if self.recent_losses else 0.0
        agent = self.agents.get(self.mode)
        eps = agent.metrics().get("epsilon", 0.0) if agent else 0.0

        self.chart_history.append(
            {
                "episodes": self.total_episodes,
                "moves": self.total_moves,
                "avg_exp": round(avg_exp, 2),
                "peak_exp": int(peak_exp),
                "best_exp": int(self.best_exp),
                "avg_ret": round(avg_ret, 1),
                "loss": round(avg_loss, 3),
                "sps": round(self.steps_per_sec, 0),
                "epsilon": round(float(eps), 4),
            }
        )

    def _choose_k_steps(self, agent: Any) -> tuple[int, float]:
        if self.turbo_steps_remaining > 0 and self.mode == "rl_ntuple":
            k = max(1, min(300, (self.turbo_steps_remaining + self.num_envs - 1) // self.num_envs))
            return k, 0.004

        if self.speed == "slow":
            return 1, 0.22
        if self.speed == "fast":
            return 1, 0.045
        if self.speed == "full":
            if self.mode == "rl_ntuple":
                return (3 if agent.lookahead >= 2 else 18), 0.03
            if self.mode == "rl_torch_dqn":
                return 2, 0.03
            if self.mode == "smart":
                return 1, 0.03
            return 18, 0.03

        # HYPER speed: maximum multi-step C OpenMP burst!
        if self.mode == "rl_ntuple":
            return (8 if agent.lookahead >= 2 else 140), 0.01
        if self.mode == "rl_torch_dqn":
            return 4, 0.01
        if self.mode == "smart":
            return 3, 0.01
        return 140, 0.01

    def _loop(self) -> None:
        while self._running:
            t0 = time.perf_counter()
            did_work = False

            with self.lock:
                if (not self.paused or self.turbo_steps_remaining > 0) and self.mode != "human":
                    agent = self.agents[self.mode]
                    k_steps, target_dt = self._choose_k_steps(agent)

                    finished, loss = agent.run_k_steps(self.env, k_steps=k_steps)
                    delta_moves = self.env.num_envs * k_steps
                    self.total_moves += delta_moves
                    if self.turbo_steps_remaining > 0:
                        self.turbo_steps_remaining = max(0, self.turbo_steps_remaining - delta_moves)
                        if self.turbo_steps_remaining == 0:
                            self.status_message = f"Turbo +1M boost complete! Best: 2^{self.best_exp} ({format_tile_exp(self.best_exp)})"
                    self._record_finished(finished, loss)
                    did_work = True
                else:
                    target_dt = 0.05

                now = time.perf_counter()
                dt_rate = now - self._last_rate_time
                if dt_rate >= 0.35:
                    self.steps_per_sec = (self.total_moves - self._last_rate_moves) / dt_rate
                    self._last_rate_time = now
                    self._last_rate_moves = self.total_moves

                if did_work:
                    self._maybe_sample_chart(now)

            elapsed = time.perf_counter() - t0
            sleep_for = target_dt - elapsed
            if sleep_for > 0.002:
                time.sleep(sleep_for)
            else:
                time.sleep(0.002)

    def handle_command(self, cmd: dict[str, Any]) -> None:
        action = cmd.get("type", "")
        with self.lock:
            if action == "toggle_pause":
                self.paused = not self.paused
                self.status_message = "Paused" if self.paused else f"Running ({self.mode}, {self.num_envs} arenas)"

            elif action == "set_mode":
                m = str(cmd.get("value", "rl_ntuple"))
                if m in self.agents or m == "human":
                    self.mode = m
                    self.turbo_steps_remaining = 0
                    for ag in self.agents.values():
                        ag.reset_episode_state()
                    self.status_message = f"Switched mode to {m}"

            elif action == "set_speed":
                sp = str(cmd.get("value", "hyper"))
                if sp in ("slow", "fast", "full", "hyper"):
                    self.speed = sp
                    self.status_message = f"Speed set to {sp.upper()}"

            elif action == "set_gen_mode":
                gm = str(cmd.get("value", "random"))
                if gm in GEN_MAP:
                    self.gen_mode_name = gm
                    self.env.gen_mode = GEN_MAP[gm]
                    self.status_message = f"Tile generator: {gm.title()}"

            elif action == "set_prog_mode":
                pm = str(cmd.get("value", "googol_10"))
                if pm in PROG_MAP:
                    self.prog_mode_name = pm
                    self.env.prog_mode = PROG_MAP[pm]
                    self.env.reset_all()
                    for ag in self.agents.values():
                        ag.reset_episode_state()
                    self.status_message = f"Progression mode: {pm}"

            elif action == "set_num_envs":
                n = int(cmd.get("value", 128))
                n = max(1, min(256, n))
                if n != self.num_envs:
                    self.num_envs = n
                    self.env = VectorGoogol2048Env(
                        num_envs=self.num_envs,
                        prog_mode=PROG_MAP[self.prog_mode_name],
                        gen_mode=GEN_MAP[self.gen_mode_name],
                        seed=int(time.time()) & 0xFFFF,
                    )
                    for ag in self.agents.values():
                        ag.on_env_resize(self.num_envs)
                    self.selected_env = min(self.selected_env, self.num_envs - 1)
                    self.status_message = f"Running {self.num_envs} parallel OpenMP arenas"

            elif action == "toggle_train":
                ag = self.agents.get(self.mode)
                if ag is not None and hasattr(ag, "train_enabled"):
                    ag.train_enabled = not ag.train_enabled
                    state = "ON (Learning)" if ag.train_enabled else "OFF (Eval only)"
                    self.status_message = f"RL Training: {state}"

            elif action == "toggle_lookahead":
                ag = self.agents["rl_ntuple"]
                ag.lookahead = 2 if ag.lookahead == 1 else 1
                self.status_message = (
                    "RL 2-Ply Expectimax Lookahead ON (Grandmaster climbing!)"
                    if ag.lookahead == 2
                    else "RL 1-Ply Fast Training Mode"
                )

            elif action == "turbo_boost":
                steps = int(cmd.get("steps", 1_000_000))
                self.mode = "rl_ntuple"
                self.agents["rl_ntuple"].train_enabled = True
                self.agents["rl_ntuple"].lookahead = 1
                self.paused = False
                self.turbo_steps_remaining += steps
                self.status_message = f"Turbo boosting +{steps:,} parallel RL steps..."

            elif action == "select_env":
                idx = cmd.get("value", "auto")
                if idx == "auto":
                    self.auto_best_spotlight = True
                else:
                    self.auto_best_spotlight = False
                    self.selected_env = max(0, min(self.num_envs - 1, int(idx)))

            elif action == "human_move":
                move = int(cmd.get("move", -1))
                if 0 <= move <= 3:
                    idx = self.selected_env if not self.auto_best_spotlight else 0
                    self.auto_best_spotlight = False
                    self.selected_env = idx
                    sub = VectorGoogol2048Env(
                        num_envs=1,
                        prog_mode=self.env.prog_mode,
                        gen_mode=self.env.gen_mode,
                    )
                    sub.boards[0] = self.env.boards[idx]
                    sub.spawn_floors[0] = self.env.spawn_floors[idx]
                    sub.rng_states[0] = self.env.rng_states[idx]
                    sub.scores[0] = self.env.scores[idx]
                    sub.episode_steps[0] = self.env.episode_steps[idx]
                    sub.episode_rel_returns[0] = self.env.episode_rel_returns[idx]

                    _, _, _, moved, finished = sub.step(np.array([move], dtype=np.int32), auto_reset=True)
                    if moved[0] or finished:
                        self.env.boards[idx] = sub.boards[0]
                        self.env.spawn_floors[idx] = sub.spawn_floors[0]
                        self.env.rng_states[idx] = sub.rng_states[0]
                        self.env.scores[idx] = sub.scores[0]
                        self.env.episode_steps[idx] = sub.episode_steps[0]
                        self.env.episode_rel_returns[idx] = sub.episode_rel_returns[0]
                        self.total_moves += 1
                        if finished:
                            self.env.episode_ids[idx] += 1
                            self._record_finished(finished, 0.0)
                        else:
                            self._record_finished([], 0.0)

            elif action == "reset_boards":
                self.env.reset_all()
                for ag in self.agents.values():
                    ag.reset_episode_state()
                self.status_message = "All parallel boards reset"

            elif action == "clear_stats":
                self.best_score = 0.0
                self.best_exp = 0
                self.googol_hits = 0
                self.total_episodes = 0
                self.highest_tile_counts.clear()
                self.recent_max_exps.clear()
                self.recent_rel_returns.clear()
                self.recent_losses.clear()
                self.chart_history.clear()
                self.status_message = "Stats & charts cleared"

            elif action == "reset_model":
                ag = self.agents.get(self.mode)
                if ag is not None and hasattr(ag, "reset_weights"):
                    ag.reset_weights()
                    self.env.reset_all()
                    self.recent_max_exps.clear()
                    self.recent_rel_returns.clear()
                    self.recent_losses.clear()
                    self.status_message = f"Reset weights for {self.mode}"

            elif action == "save_model":
                ag = self.agents.get(self.mode)
                if ag is not None and hasattr(ag, "save"):
                    ext = ".npz" if self.mode == "rl_ntuple" else ".pt"
                    path = CKPT_DIR / f"{self.mode}{ext}"
                    ag.save(path)
                    self.status_message = f"Saved checkpoint: checkpoints/{path.name}"

            elif action == "load_model":
                ag = self.agents.get(self.mode)
                if ag is not None and hasattr(ag, "load"):
                    ext = ".npz" if self.mode == "rl_ntuple" else ".pt"
                    path = CKPT_DIR / f"{self.mode}{ext}"
                    ok = ag.load(path)
                    self.status_message = (
                        f"Loaded checkpoint: checkpoints/{path.name}"
                        if ok
                        else f"No saved checkpoint found at checkpoints/{path.name}"
                    )

    def snapshot(self) -> dict[str, Any]:
        with self.lock:
            max_exps = self.env.boards.max(axis=1)
            scores = self.env.scores
            floors = self.env.spawn_floors
            ep_ids = self.env.episode_ids

            # Rank arenas for Auto-Follow Best and Top-5 leaderboard
            order = np.lexsort((-scores, -max_exps))
            best_idx = int(order[0])
            spot_idx = best_idx if self.auto_best_spotlight else min(self.selected_env, self.num_envs - 1)

            top5 = []
            for idx in order[:5]:
                i = int(idx)
                me = int(max_exps[i])
                top5.append(
                    {
                        "id": i,
                        "max_exp": me,
                        "max_label": format_tile_exp(me),
                        "score_fmt": format_big_int(float(scores[i])),
                        "ep": int(ep_ids[i]),
                    }
                )

            # Compact per-arena list for ultra-fast Canvas rendering of 128..256 boards
            boards_list = self.env.boards.tolist()
            arenas = [
                {
                    "id": i,
                    "b": boards_list[i],
                    "s": format_big_int(float(scores[i])),
                    "m": int(max_exps[i]),
                    "f": int(floors[i]),
                    "e": int(ep_ids[i]),
                }
                for i in range(self.num_envs)
            ]

            spot_me = int(max_exps[spot_idx])
            spotlight = {
                "id": spot_idx,
                "board": boards_list[spot_idx],
                "score_fmt": format_big_int(float(scores[spot_idx])),
                "max_exp": spot_me,
                "max_label": format_tile_exp(spot_me),
                "floor": int(floors[spot_idx]),
                "episode": int(ep_ids[spot_idx]),
            }

            total_ep = max(1, self.total_episodes)
            hist_rows = []
            for exp in sorted(self.highest_tile_counts.keys()):
                cnt = self.highest_tile_counts[exp]
                hist_rows.append(
                    {
                        "exp": exp,
                        "label": format_tile_exp(exp),
                        "count": cnt,
                        "pct": round((cnt / total_ep) * 100.0, 1),
                    }
                )

            ag = self.agents.get(self.mode)
            agent_metrics = (
                ag.metrics()
                if ag is not None
                else {"agent": "human", "total_steps": 0, "loss": 0.0, "epsilon": 0.0, "lr": 0.0, "train_enabled": False}
            )

            return {
                "config": {
                    "mode": self.mode,
                    "speed": self.speed,
                    "gen_mode": self.gen_mode_name,
                    "prog_mode": self.prog_mode_name,
                    "num_envs": self.num_envs,
                    "paused": self.paused,
                    "auto_best": self.auto_best_spotlight,
                    "spotlight_idx": spot_idx,
                    "train_enabled": bool(agent_metrics.get("train_enabled", False)),
                    "lookahead": int(self.agents["rl_ntuple"].lookahead),
                    "turbo_remaining": int(self.turbo_steps_remaining),
                },
                "stats": {
                    "best_score_fmt": format_big_int(self.best_score),
                    "best_exp": int(self.best_exp),
                    "best_tile_label": format_tile_exp(int(self.best_exp)) if self.best_exp > 0 else "0",
                    "googol_progress_pct": round(min(100.0, (self.best_exp / GOOGOL_EXP) * 100.0), 2),
                    "googol_hits": self.googol_hits,
                    "total_episodes": self.total_episodes,
                    "total_moves": self.total_moves,
                    "steps_per_sec": round(self.steps_per_sec, 0),
                    "highest_numbers": hist_rows[-12:],
                    "status_message": self.status_message,
                },
                "agent": agent_metrics,
                "spotlight": spotlight,
                "top5": top5,
                "arenas": arenas,
                "chart": list(self.chart_history),
            }


app = FastAPI(title="Googol 2048 Parallel RL Simulator")
hub = SimulationHub(num_envs=128)


@app.get("/")
async def index():
    return FileResponse(WEB_DIR / "index.html")


@app.get("/api/state")
async def get_state():
    return hub.snapshot()


@app.websocket("/ws")
async def websocket_endpoint(ws: WebSocket):
    await ws.accept()

    async def sender():
        try:
            while True:
                payload = hub.snapshot()
                await ws.send_text(json.dumps(payload, separators=(",", ":")))
                await asyncio.sleep(0.055)  # ~18 FPS silky smooth even at 256 arenas
        except Exception:
            pass

    async def receiver():
        try:
            while True:
                raw = await ws.receive_text()
                cmd = json.loads(raw)
                hub.handle_command(cmd)
        except WebSocketDisconnect:
            pass
        except Exception:
            pass

    send_task = asyncio.create_task(sender())
    recv_task = asyncio.create_task(receiver())
    _, pending = await asyncio.wait({send_task, recv_task}, return_when=asyncio.FIRST_COMPLETED)
    for t in pending:
        t.cancel()


if WEB_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")


if __name__ == "__main__":
    print("Starting Googol-2048 Parallel RL Simulator (128 OpenMP arenas) on http://localhost:8048")
    uvicorn.run(app, host="0.0.0.0", port=8048, log_level="info")
