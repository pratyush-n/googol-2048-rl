# Googol-2048 Parallel RL Simulator

A high-speed, C-accelerated 2048 simulator & live parallel RL training lab built to scale from `2` all the way past a **Googol ($10^{100}$, reached at $2^{333} \approx 1.75 \times 10^{100}$)**.

## Quick Start

Launch the live web simulator & parallel RL trainer:

```bash
bash /projects/2048/run.sh
```

Then open **http://localhost:8048** in your browser.

## What's Inside

- **[`env/_fast2048.c`](env/_fast2048.c)** & **[`env/game2048.py`](env/game2048.py)**:
  - Stores tiles as `uint16` power-of-2 exponents (`0` = empty, `e` = $2^e$, up to $2^{65534}$).
  - Exact arbitrary-precision Python `int` scores (never overflows at $10^{100}+$).
  - Scale-invariant relative observations (`0..15`) so RL policies learned on `2..4096` generalize zero-shot all the way to **Googol ($2^{333} > 10^{100}$)**.
  - **Progression modes**:
    - `Googol 10^100 (10-tier)`: authentic 4x4 challenge that smoothly lifts the spawn floor above 4096 with floor-promotion so reaching $2^{333}$ is genuinely achievable without deadlocked low tiles.
    - `Googol Turbo (7-tier)`: faster tier climb so you can watch RL agents race toward $10^{100}$ live.
    - `Classic 2 / 4`: standard Gabriele Cirulli 2048 rules.
  - **Tile generators**: `Random` (90% base / 10% base+1) and `Evil` (adversarial worst-case placement).
  - Includes both `VectorGoogol2048Env` (parallel batch stepping) and `Googol2048GymEnv` (standard `gymnasium.Env`).

- **Built-in RL Agents & AI Baselines (`agents/`)**:
  - **[`agents/ntuple_td.py`](agents/ntuple_td.py)**: OpenMP-parallelized hybrid 4-tuple + 5-tuple Temporal Coherence TD(0) Afterstate RL with 8× dihedral symmetry (~500k–800k+ moves/sec across 128–256 arenas on CPU) plus optional **2-Ply RL Expectimax Lookahead** and **⚡ Turbo +1M Steps** boost.
  - **[`agents/torch_dqn.py`](agents/torch_dqn.py)**: PyTorch multi-branch CNN Afterstate Value Network (Double-DQN style with Experience Replay & Target Network).
  - **[`agents/baselines.py`](agents/baselines.py)**: OpenMP-accelerated Expectimax (`Smart`), 1-ply `Priority-based` heuristic, and `Random`.
- **HiDPI Canvas Wall (`web/`)**: Renders 16–256 live parallel boards simultaneously at ~18–20 FPS with click-to-spotlight, Top-5 Live Leaderboard, and Googol milestone badges.

- **Headless Fast Training CLI**:
  ```bash
  /projects/2048/.venv/bin/python /projects/2048/train_cli.py --agent ntuple --envs 32 --steps 500000 --prog googol_7
  ```
  Saves checkpoints to `checkpoints/` which you can load straight into the Web UI with **Load RL**.

## Plugging In Your Own RL Model

Use `VectorGoogol2048Env` (for fast parallel rollouts) or `Googol2048GymEnv` (for standard Gymnasium / Stable-Baselines3 / custom PyTorch loops):

```python
from env import VectorGoogol2048Env, PROG_GOOGOL_10

env = VectorGoogol2048Env(num_envs=32, prog_mode=PROG_GOOGOL_10)
obs = env.reset_all()  # shape (32, 16), scale-invariant relative exponents in [0..15]
```
