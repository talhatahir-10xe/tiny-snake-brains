# Tiny Snake Brains

**How little does an AI need to master Snake?** An open study of tiny neural networks (measured in parameters and bytes) and minimal inputs, trained overnight on one laptop GPU.

![The 31-parameter network, greedy and the Hamiltonian cycle playing the same game](figures/F2_gameplay_n6.gif)

**Headline results (6×6 unless marked, 1,000 held-out test games each; best seed shown, see the post for both):**

| | parameters | bytes | inputs | board filled | games won |
|---|---|---|---|---|---|
| smallest network winning ≥ 90% | **31** | 124 | 10 | 99.7% | 98.0% |
| plain linear model on the same 10 inputs | 33 | 132 | 10 | 99.9% | 99.5% |
| best possible player with 3 yes/no inputs (all 6,561 lookup tables tried) | (a table) | | 3 | 87.3% | 52.7% |
| best "classic" model (danger + food direction, 6 inputs) | 323 | 1,292 | 6 | 65% | 0% |
| greedy baseline / Hamiltonian cycle | | | | 43% / 100% | 0% / 100% |
| **8×8:** linear on the same 10 inputs (chosen on 6×6) | 33 | 132 | 10 | 99.5% | 97.5% |
| **8×8:** linear on all 55 inputs | 168 | 672 | 55 | 98.8% | 93.7% |

| no flood fills (49 inputs), linear, trained 8× longer | 150 | 600 | 49 | 99.5% | 97.7% |

The inputs matter more than the size. One flood-fill input (*"if I go this way, can I still reach my own tail?"*) makes 31-parameter winners possible; without any search, a 150-parameter linear model still wins 96–98% of games, but only with about eight times more training.

- **Play against the AI** (you vs. a tiny network, side by side, in your browser): [talhatahir-10xe.github.io/tiny-snake-brains](https://talhatahir-10xe.github.io/tiny-snake-brains/)
- **Read the case study:** [blog/post.md](blog/post.md), or on the site: [blog.html](https://talhatahir-10xe.github.io/tiny-snake-brains/blog.html)

(The site links work once the repo is public and GitHub Pages is enabled.)

## What's in here

| Part | Where |
|---|---|
| Batched Snake arena in PyTorch (thousands of games at once, `torch.compile` fast path) | `snakelab/env_batched.py`, `snakelab/features.py` |
| Plain-Python reference game (the source of truth for the rules) | `snakelab/env_reference.py`, `snakelab/features_reference.py` |
| 55 candidate inputs with cost tiers (local / geometry / search) and 3 decoys | `snakelab/feature_spec.py` |
| Model ladder (linear, 2 to 64 hidden neurons; max 3,779 parameters) | `snakelab/models.py` |
| Evolution strategies (many runs trained in one batch), PPO, DAgger distillation (implemented; not run in this study for lack of time) | `snakelab/es.py`, `snakelab/ppo.py`, `snakelab/distill.py` |
| Importance tests (scramble, remove-and-retrain, gated inputs), elimination ladder | `snakelab/importance.py`, `snakelab/experiments.py` |
| Laptop safety: thermal guard, cooling breaks, throttle, checkpoints | `snakelab/safety.py`, `configs/safety.yaml` |
| Resumable experiment queue (the one command for long runs) | `scripts/run_queue.py` |
| Raw results (every figure is built from these CSVs) | `results/` |
| Figures | `figures/` (`scripts/make_figures.py`, `scripts/e8_inside.py`) |
| Website: human vs. AI game, plain JavaScript, no build step | `site/` |

## Reproduce

Requirements: Python 3.10+, PyTorch with CUDA (tested on 2.4 + RTX 2070 laptop), Node 18+ for the JS parity test.

```bash
pip install -e ".[dev]"
pytest                                  # env/feature parity (Python vs PyTorch, CPU + compiled GPU), JS parity, safety
python3 scripts/run_queue.py --hours 8  # every experiment, in priority order; safe to stop and re-run
python3 scripts/make_figures.py         # all figures from results/*.csv
python3 scripts/e8_inside.py            # inside the smallest winner (weights, decision tree, GIFs)
python3 scripts/export_site.py          # export models to site/models + JS parity vectors
node site/js/test_parity.mjs            # JS must replay the Python games exactly
python3 scripts/build_blog.py           # blog/post.md -> site/blog.html
```

Individual steps: `python3 -m snakelab.experiments CORE6` (see `STEPS` in `snakelab/experiments.py`).

### Laptop safety

Every long run goes through `snakelab/safety.py`: it polls GPU and CPU temperatures every 5 s, pauses when hot, stops (after saving) when very hot, takes a 5-minute break every 15 minutes, throttles to ~65% busy, and checkpoints every 4 minutes. A hot stop or Ctrl+C never loses more than a few minutes; re-running the queue continues where it left off. Thresholds are in `configs/safety.yaml`.

Two things this laptop taught me, now built in:
- **The GPU heats about 3 °C per second**, faster than one training iteration, so pausing *between* iterations overshoots. A pacer inside the game loop (`Guard.pace`) reads the temperatures every 0.5 s, lowers the duty cycle as they rise, and holds the loop at the pause limit.
- **Even one extra CPU-bound script next to training can push the CPU past 95 °C.** Run analysis beside a training job through `python3 scripts/cool_run.py -- <command>`, which freezes it whenever the CPU passes 75 °C.

## Game rules (identical in Python, PyTorch and JavaScript)

N×N board; start length 3 at the centre heading right; actions are relative (left / straight / right); hitting a wall or the body kills (the tail cell is free because it moves); eating grows by one and spawns food on the k-th empty cell, k = hash32(seed, food_counter) mod #empty; win when the board is full; starve after 2·N² steps without food. Rewards for PPO: +1 eat, −1 death, +5 win.

## Publishing (for the owner)

The repo is private while the study runs. To publish:

```bash
gh repo edit talhatahir-10xe/tiny-snake-brains --visibility public --accept-visibility-change-consequences
gh api -X POST repos/talhatahir-10xe/tiny-snake-brains/pages -f "build_type=workflow"
```

The Pages workflow in `.github/workflows/pages.yml` deploys the `site/` folder on every push to `main`.

## License

MIT
