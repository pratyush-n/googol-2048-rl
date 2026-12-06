"""
Standalone headless parallel RL training script for Googol-2048.
Train fast in the terminal and save checkpoints that the Web UI can load live!

Example:
    /projects/2048/.venv/bin/python /projects/2048/train_cli.py --agent ntuple --envs 32 --steps 500000 --prog googol_7
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from agents import NTupleTDAgent, TorchAfterstateDQNAgent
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

CKPT_DIR = Path(__file__).resolve().parent / "checkpoints"
CKPT_DIR.mkdir(exist_ok=True)


def main():
    parser = argparse.ArgumentParser(description="Train Googol-2048 RL models in parallel.")
    parser.add_argument("--agent", choices=["ntuple", "torch_dqn"], default="ntuple")
    parser.add_argument("--envs", type=int, default=32, help="Number of parallel environments")
    parser.add_argument("--steps", type=int, default=500_000, help="Total environment steps")
    parser.add_argument("--prog", choices=["classic", "googol_10", "googol_7"], default="googol_10")
    parser.add_argument("--gen", choices=["random", "evil"], default="random")
    parser.add_argument("--resume", action="store_true", help="Resume from saved checkpoint if available")
    args = parser.parse_args()

    prog_map = {"classic": PROG_CLASSIC, "googol_10": PROG_GOOGOL_10, "googol_7": PROG_GOOGOL_7}
    gen_map = {"random": GEN_RANDOM, "evil": GEN_EVIL}

    env = VectorGoogol2048Env(
        num_envs=args.envs,
        prog_mode=prog_map[args.prog],
        gen_mode=gen_map[args.gen],
        seed=42,
    )

    if args.agent == "ntuple":
        agent = NTupleTDAgent(num_envs=args.envs)
        ckpt_path = CKPT_DIR / "rl_ntuple.npz"
    else:
        agent = TorchAfterstateDQNAgent(num_envs=args.envs)
        ckpt_path = CKPT_DIR / "rl_torch_dqn.pt"

    if args.resume and agent.load(ckpt_path):
        print(f"Resumed checkpoint from {ckpt_path} (steps={agent.total_steps:,})")

    t0 = time.perf_counter()
    last_log = t0
    episodes = 0
    best_exp = 0
    best_score = 0
    googol_hits = 0
    recent_exps: list[int] = []

    steps_done = 0
    while steps_done < args.steps:
        finished, loss = agent.step_parallel(env)
        steps_done += args.envs

        curr_max = int(env.boards.max())
        if curr_max > best_exp:
            best_exp = curr_max
        for s in env.scores:
            if s > best_score:
                best_score = s

        for ep in finished:
            episodes += 1
            recent_exps.append(ep["max_exp"])
            if len(recent_exps) > 100:
                recent_exps.pop(0)
            if ep["reached_googol"]:
                googol_hits += 1

        now = time.perf_counter()
        if now - last_log >= 2.0 or steps_done >= args.steps:
            sps = steps_done / max(1e-6, now - t0)
            avg_e = sum(recent_exps) / len(recent_exps) if recent_exps else curr_max
            print(
                f"steps={steps_done:8,d} | eps={episodes:5d} | {sps:8,.0f} steps/s | "
                f"avg_exp={avg_e:5.1f} | best=2^{best_exp} ({format_tile_exp(best_exp)}) | "
                f"best_score={format_big_int(best_score)} | googols={googol_hits} | loss={loss:.3f}"
            )
            last_log = now

    agent.save(ckpt_path)
    print(f"\nSaved trained model to {ckpt_path}")
    print(f"Googol target: 2^{GOOGOL_EXP} (~1.75e100) | Best reached: 2^{best_exp} ({format_tile_exp(best_exp)})")


if __name__ == "__main__":
    main()
