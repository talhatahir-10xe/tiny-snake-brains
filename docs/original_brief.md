# Project brief: How little does an AI need to master Snake?

> Hand-off document for Claude Code. Read the whole file before writing any code.
> Owner: Talha Tahir (GitHub: `talhatahir-10xe`). Written December 2026.

---

## 0. Summary for Claude Code

Build an open-source study that answers one question:

**"How small can an AI get, and how little information can it be given, while still mastering the game Snake? And which pieces of information actually matter?"**

The spirit of the project: tiny models (measured in parameters and in bytes of weights) that can still play Snake as well as or better than a person. Let the results decide the exact numbers and the headline. Don't assume any target size in advance.

You will build four things:

1. **Code (GitHub repo):** a fast, parallel Snake "arena" in PyTorch that runs thousands of games at once on the GPU, 55 candidate input features, a ladder of small neural networks, two training methods (evolution strategies and PPO), and the experiments.
2. **Results:** CSV data plus figures from a fixed set of experiments.
3. **A case study / blog post:** human, plain-language, with charts and visuals. It explains the findings and how the setup (the "arena") was built.
4. **A GitHub Pages site:** an interactive page where a human plays Snake on one board while a tiny trained AI plays on a second board, side by side. The AI runs in the visitor's browser (plain JavaScript, on the CPU). No server.

Work fast and finish the whole build in one working session. Long training runs go into a resumable queue that runs in the background with safety limits (Section 9).

**Top priority above everything else: the owner's laptop must stay safe.** It's a laptop with an RTX 2070 (8 GB). Training must save progress constantly, take cooling breaks, and pause or stop on high temperatures. See Section 9. That section isn't optional.

---

## 1. Background: why this project exists

Talha is a senior ML engineer specialising in low-level ML systems (custom CUDA kernels, GPU profiling, LLM inference engines). He wants a project that upgrades his public profile (GitHub, LinkedIn, CV) and teaches him something new.

We went through several iterations before landing here:

- Research ideas around training-free LLM speedups (KV-cache skipping, ray-tracing-core attention, vocabulary pruning, and others). Each one turned out to have been published already.
- Another LLM inference engine. Rejected: he already built one (CuQwen) and wants something new.
- Contributing to llama.cpp. Rejected: he wants to build something from scratch.
- A GPU Game Boy emulator for Pokémon RL. Interesting, but too large in scope.
- **The final choice:** a focused study of **minimal AI for one game (Snake)**: how small the model can get, how few inputs it needs, and which inputs matter. It's new territory for him (reinforcement learning, evolution strategies, experiment design), it's visual and shareable, and it fits his hardware.

### Constraints

| Constraint | Detail |
|---|---|
| Hardware | **Laptop** with RTX 2070, 8 GB VRAM. Treat thermals as a hard constraint. |
| Stack | **Python and PyTorch only.** No custom CUDA. No JAX. |
| Model size | Small. **Largest model is a few thousand parameters** (roughly 4k max). |
| Size reporting | Report model size as **parameter count** and as **float32 weight bytes** (parameters × 4). Don't use quantization, low-bit weights or compression tricks; they overlap with his employer's work. No camera/ISP topics either. |
| Hosting | GitHub repo plus GitHub Pages (free, static). |

---

## 2. The research questions

The case study must answer these, in this priority order:

1. **Which inputs matter?** Out of 55 candidate inputs, rank them by importance using several methods, with decoy inputs as a sanity check.
2. **How few inputs are enough?** Find the smallest input set that still masters each board size (the "elimination ladder").
3. **How small can the brain be?** For each input set, find the smallest model (parameters and bytes) that still masters the game.
4. **The trade-off map:** inputs × model size → performance, shown as one heatmap. Can fewer inputs be compensated by a bigger brain, or vice versa?
5. **Does difficulty change the answer?** Do bigger boards need different or more inputs? (For example, "free space" inputs may only matter on bigger boards.)
6. **Tiny AI vs. human:** how do the smallest masters compare with a human player? (Use Talha's own games as the human reference; see Section 10.)
7. **Evolution vs. PPO:** which training method works better for tiny models?
8. **Teacher and student:** can a tiny model that fails when trained alone succeed by imitating a larger trained model? If yes, the limit is learning, not capacity.
9. **What did the smallest winner learn?** Visualise its decision rules and compare them with simple hand-written strategies.

---

## 3. Deliverables

### 3.1 GitHub repository
- Clean, documented Python package with tests.
- One command to reproduce each experiment (resumable).
- `results/` with the raw CSVs that every figure is built from.
- `README.md` with a short summary, a headline figure, a link to the demo, a link to the blog post, and reproduction steps.
- License: MIT, unless Talha says otherwise.

### 3.2 Case study / blog post
- `blog/post.md`: the full case study in Markdown, ready for dev.to, Medium or Hashnode, and a LinkedIn article.
- The same content as a page on the GitHub Pages site (`site/blog.html` or similar).
- Human tone, visuals, charts. See Section 11.

### 3.3 GitHub Pages site
- `index.html`: the human vs. AI game (two boards).
- `blog.html`: the case study.
- Exported tiny models as small JSON files.
- Works on desktop (arrow keys and WASD) and mobile (swipe).

### 3.4 Results package
- `results/runs.csv`: one row per training run (config, parameter count, weight bytes, inputs used, metrics, wall time, seed).
- `results/importance_*.csv`, `results/elimination_*.csv`, `results/heatmap_*.csv`, `results/human_baseline.csv`.
- `figures/*.svg` and `figures/*.png` for the blog and README.
- Best checkpoints for each experiment cell (small files).

---

## 4. Tech stack and repo layout

- Python 3.11+, PyTorch (CUDA build), NumPy, pandas, matplotlib, tqdm, PyYAML, pytest.
- `pynvml` (nvidia-ml-py) for GPU temperature. `psutil` for CPU temperature where the OS exposes it.
- Website: plain HTML, CSS and vanilla JavaScript. **No build step, no framework.** Chart.js from a CDN only if a chart needs interactivity; otherwise embed SVGs from matplotlib.
- Detect the OS (Linux or Windows) at the start and tell Talha which features are available (for example, CPU temperature reading).

Suggested layout (adjust if there's a good reason):

```
<repo-name>/
├── README.md
├── LICENSE
├── pyproject.toml
├── configs/                  # YAML configs for every experiment
├── snakelab/
│   ├── __init__.py
│   ├── rng.py                # shared deterministic hash RNG (Python/torch/JS identical)
│   ├── env_reference.py      # plain-Python single-game Snake (the source of truth)
│   ├── env_batched.py        # PyTorch batched Snake (thousands of games at once)
│   ├── features.py           # all 55 input features, batched
│   ├── features_reference.py # same features, plain Python, for parity tests
│   ├── models.py             # policy ladder + input-gate model
│   ├── es.py                 # evolution strategies (batched population)
│   ├── ppo.py                # PPO on the batched env
│   ├── distill.py            # teacher -> student imitation
│   ├── evaluate.py           # fixed-seed evaluation protocol
│   ├── baselines.py          # random, greedy, Hamiltonian cycle
│   ├── importance.py         # scramble test, remove-and-retrain, elimination ladder
│   ├── safety.py             # thermal guard, duty cycle, checkpoint helpers  (Section 9)
│   ├── runner.py             # resumable experiment queue
│   └── export.py             # export models + test vectors to JSON for the website
├── scripts/
│   ├── benchmark_arena.py
│   ├── run_queue.py          # the ONE entry point Talha uses for long runs
│   ├── play_human.py         # optional local way to record human games (or use the site)
│   └── make_figures.py
├── tests/
├── results/
├── figures/
├── checkpoints/              # gitignored except the final best models
├── blog/
│   ├── post.md
│   └── assets/
└── site/                     # GitHub Pages root (or /docs)
    ├── index.html            # human vs AI game
    ├── blog.html
    ├── js/ (game.js, features.js, policy.js, rng.js)
    ├── models/*.json
    └── assets/
```

Ask Talha for the repository name before creating it. Placeholder: `tiny-snake-brains`.

---

## 5. Game specification (exact rules)

These rules must be identical in `env_reference.py`, `env_batched.py` and the website's `game.js`.

- **Board:** N×N grid. Board sizes for the study: **N ∈ {6, 8, 10, 12}**. Add 14 only if compute allows.
- **Coordinates:** `(row, col)`, with `(0, 0)` at top-left. Cells are flattened row-major: `idx = row * N + col`.
- **Start:** length 3, horizontal, head at `(N//2, N//2)`, body extending to the left, heading **right**. Deterministic.
- **Actions (relative):** `0 = turn left`, `1 = straight`, `2 = turn right`, relative to the current heading. (The website converts the human's absolute arrow keys; a 180° reversal is ignored.)
- **Movement order per step:**
  1. Compute the new head from the heading and action.
  2. Death if the new head is outside the board.
  3. Death if the new head hits the body. **The current tail cell counts as free**, because the tail moves this step, **unless** the snake is about to eat (then the tail stays).
  4. If the new head is on food: the length grows by 1 (tail not removed), `steps_since_food = 0`, and new food spawns.
  5. Otherwise: the tail is removed and `steps_since_food += 1`.
- **Win:** the snake's length equals N² (board full). The episode ends as a win.
- **Starvation:** if `steps_since_food >= 2 * N * N`, the episode ends as a loss. This leaves enough slack for a Hamiltonian-cycle strategy, which needs at most N² − 1 steps per food.
- **Food spawn (deterministic, cross-language):**
  - Each game has a `seed` (uint32). Each spawn uses `k = hash32(seed, food_counter) mod num_empty_cells`. Food goes on the k-th empty cell in row-major order.
  - `hash32` is a simple 32-bit mixing function (e.g. a mulberry32- or splitmix-style mix). It must be implemented identically in Python, in PyTorch (int64 tensors masked with `& 0xFFFFFFFF`) and in JavaScript (`Math.imul` or `>>> 0`). Put it in `rng.py` and `site/js/rng.js`, with shared test vectors.
- **Rewards (for PPO):** +1 for eating, −1 for dying (wall, self or starvation), +5 extra for winning, 0 otherwise. No distance shaping by default. Add an optional, clearly labelled shaping flag only if PPO fails to learn on 6×6.
- **ES fitness:** mean board-fill fraction over K episodes, plus 1.0 × win rate. Defaults in configs.

---

## 6. The parallel arena (batched environment)

This is the "emulation" part of the project, and the case study must explain it (Section 11).

### 6.1 Design
- All game state lives in PyTorch tensors on the GPU, with a batch dimension B (thousands of games):
  - `body_age: int16 [B, N, N]`: 0 = empty; otherwise how many steps until that cell frees (a cheap way to represent the body). Alternatively keep a ring buffer of body cells. Choose whichever is simpler and faster, and document why.
  - `head: [B, 2]`, `heading: [B]`, `length: [B]`, `food: [B]`, `steps_since_food: [B]`, `food_counter: [B]`, `seed: [B]`, `done: [B]`, `won: [B]`.
- `step(actions: LongTensor[B]) -> (obs, reward, done, info)`, fully vectorized with no Python loop over games.
- Finished games auto-reset to a fresh state with a new seed (from a seed schedule, so it's reproducible).
- `torch.compile` is optional: use it only if it works on Turing (sm_75) without errors, and keep an eager fallback.

### 6.2 Correctness (non-negotiable)
- `tests/test_parity.py`: run M games with random actions in both `env_reference.py` and `env_batched.py` using identical seeds. Every step must match exactly: head, body, food, reward, done.
- The same parity test applies to features: `features_reference.py` vs. `features.py`.
- Later, a JS parity test: `export.py` writes JSON test vectors (states → features → model output → action). A small Node script (`site/js/test_parity.mjs`) checks that the JS feature code and policy reproduce them exactly (features within 1e-6, same argmax action).

### 6.3 Benchmark
`scripts/benchmark_arena.py` measures game-steps per second for B ∈ {64, 256, 1k, 4k, 16k} and N ∈ {6, 8, 10, 12}, with and without feature computation. It saves `results/arena_benchmark.csv` and a figure. This feeds the "how I built the arena" section. **It must respect the thermal guard and stay short** (a few seconds per setting).

---

## 7. Input features (the core of the study)

All features are computed **relative to the snake's heading**:
- F = forward, L = left, R = right.
- "Forward offset" means positive in the direction the snake faces.
- "Side offset" means positive to the snake's right.

All values are scaled into [−1, 1] or [0, 1] as stated. Every feature has a stable name, a group, and an index in `features.py`. Each experiment chooses a **subset** of features by name.

### Group A: Immediate danger (3)
| Name | Definition | Range |
|---|---|---|
| `danger_F`, `danger_L`, `danger_R` | 1 if moving there now would kill the snake (wall or body, using the same tail rule as the game), else 0 | {0, 1} |

### Group B: Distance rays (6)
| Name | Definition | Range |
|---|---|---|
| `wall_dist_F/L/R` | Number of cells before the wall along that ray, divided by (N − 1) | [0, 1] |
| `body_dist_F/L/R` | Distance to the first body cell along that ray, divided by (N − 1); 1.0 if none | [0, 1] |

### Group C: Food (6)
| Name | Definition | Range |
|---|---|---|
| `food_fwd` | Food forward offset / (N − 1) | [−1, 1] |
| `food_side` | Food side offset / (N − 1) | [−1, 1] |
| `food_dist` | Manhattan distance to food / (2(N − 1)) | [0, 1] |
| `food_is_F/L/R` | 1 if that move reduces the Manhattan distance to food | {0, 1} |

These overlap on purpose. The study should show how overlapping inputs confuse importance tests.

### Group D: Free space (3)
| Name | Definition | Range |
|---|---|---|
| `space_F/L/R` | After a hypothetical move in that direction: cells reachable from the new head by flood fill through empty cells, divided by the number of empty cells. 0 if the move is deadly. | [0, 1] |

Flood fill must be batched (for example, repeated 4-neighbour dilation with a mask, up to N² iterations or until it converges). This is the most expensive feature: compute it only if a selected feature needs it, and measure its cost in the benchmark.

### Group E: Tail (6)
| Name | Definition | Range |
|---|---|---|
| `tail_fwd`, `tail_side` | Tail-tip offset, scaled like food | [−1, 1] |
| `tail_dist` | Manhattan distance to the tail / (2(N − 1)) | [0, 1] |
| `tail_reach_F/L/R` | 1 if the tail tip is reachable by flood fill after that move (treat the tail cell as free), else 0 | {0, 1} |

### Group F: Self (4)
| Name | Definition | Range |
|---|---|---|
| `length_frac` | length / N² | [0, 1] |
| `hunger` | steps_since_food / (2N²) | [0, 1] |
| `head_row`, `head_col` | Absolute head position / (N − 1) | [0, 1] |

Absolute heading is deliberately excluded, because the relative frame makes it redundant. Mention this in the blog.

### Group G: Local view (24, treated as one group)
| Name | Definition | Range |
|---|---|---|
| `view_r{-2..2}_c{-2..2}` | A 5×5 window centred on the head, rotated into the head's frame (forward = up), excluding the head cell. 1 = wall or body, 0 = free. Food is not marked. | {0, 1} |

### Group H: Decoys (3)
| Name | Definition | Range |
|---|---|---|
| `decoy_noise` | Fresh uniform random number every step | [0, 1] |
| `decoy_gauss` | Fresh Gaussian noise, clipped and scaled | [−1, 1] |
| `decoy_episode` | One random constant per episode | [0, 1] |

**Total: 3 + 6 + 6 + 3 + 6 + 4 + 24 + 3 = 55 inputs.** Decoys must always rank at the bottom in importance tests; if they don't, treat it as a bug or a method problem, and investigate before trusting the results.

### Named feature sets (for convenience)
- `ALL`: all 55.
- `NO_VIEW`: everything except group G (31).
- `CLASSIC`: danger (3) + food_is (3), 6 inputs. This is close to the set most hobby Snake tutorials use; useful as a reference point.
- The elimination ladder produces the rest.

---

## 8. Models and training

### 8.1 Model ladder (keep it small)
- `linear`: inputs → 3 logits (no hidden layer). Parameters = 3 × (I + 1).
- `mlp_h{H}`: inputs → H (tanh or ReLU, pick one and keep it fixed) → 3, for H ∈ {2, 4, 8, 16, 32, 64}.
- Hard cap: about 4,000 parameters. With 55 inputs and H = 64 that's 55×64 + 64 + 64×3 + 3 = 3,779 parameters (about 15 KB in float32).
- `gated` variant (for the "let the AI choose" experiment): a learnable per-input gate (sigmoid, or hard-concrete, which allows exact zeros) multiplies each input before the network. An L1 or L0 penalty on the gates pushes unneeded inputs to zero. Log the gate values over training.
- Every model reports its exact parameter count and float32 weight bytes. Store both in `runs.csv`.

### 8.2 Evolution strategies (`es.py`)
- OpenAI-style ES with antithetic sampling, rank-based fitness shaping, Adam on the mean, fixed noise σ (configurable).
- The whole population is evaluated at once. Weights are stored as one tensor `[P, ...]`, with `torch.bmm` (or `torch.func.vmap`) running all policies on their own games in the batched arena.
- Optional speed-up: train several model sizes in one batched run, if it keeps the code simple.
- Defaults (tune lightly on 6×6, then freeze): population 512–2048, 4–8 episodes per member, σ = 0.05–0.1. These are starting points, not truths.

### 8.3 PPO (`ppo.py`)
- Standard clipped PPO with GAE, on the batched env (e.g. 1024–4096 parallel games).
- The value network may be slightly larger than the policy, but **report only the policy's size** as the model size, and say so clearly in the blog. The value network isn't needed at play time.

### 8.4 Teacher and student (`distill.py`)
- Teacher: the best `mlp_h64` on the `ALL` features for a given board size.
- Student: a smaller model, or one with fewer inputs. Train it on states visited by the student itself while copying the teacher's actions (DAgger-style: roll out the student, label with the teacher, mix into the dataset, train with cross-entropy). Then optionally fine-tune with ES.
- Compare students trained this way against the same model trained from scratch.

### 8.5 Baselines (`baselines.py`)
- `random`: uniform actions.
- `greedy`: move toward food unless that move is deadly.
- `hamiltonian`: follow a fixed Hamiltonian cycle. It always wins, but slowly. Report its steps per game as the "safe but boring" reference.

---

## 9. Laptop safety: thermal guard, cooling breaks, checkpoints (MANDATORY)

The owner's laptop safety is the top priority. **Every long-running process (training, sweeps, benchmarks) must go through `safety.py`.** If a rule here conflicts with speed, safety wins.

### 9.1 Thermal guard
- A background thread polls GPU temperature every 5 seconds via `pynvml`. It also polls CPU temperature via `psutil.sensors_temperatures()` where available; on Windows this often isn't available, in which case log it once and rely on the GPU reading plus the duty cycle.
- Default thresholds (configurable in `configs/safety.yaml`):

| Reading | Soft limit: pause | Resume below | Hard limit: save and exit |
|---|---|---|---|
| GPU | 78 °C | 65 °C | 85 °C |
| CPU (if readable) | 85 °C | 70 °C | 92 °C |

- **Soft limit:** finish the current iteration, save a checkpoint, sleep until the temperature drops below the resume level, then continue. Log every pause.
- **Hard limit:** save a checkpoint immediately, then exit with a clear message ("Laptop too hot: stopped safely. Resume with …").
- If `pynvml` can't read the GPU temperature, refuse to start long runs until Talha confirms. Print how to check manually (`nvidia-smi`).

### 9.2 Duty cycle (scheduled cooling breaks)
- Defaults: train for **20 minutes, then cool down for 5 minutes** (GPU idle; the process just sleeps). Also **2 minutes between experiments** in the queue.
- An optional throttle (for example, a short sleep between iterations) keeps the average load moderate. Default on, around 70% busy time.
- Batch sizes default to moderate values (for example, ≤ 4096 games). Never auto-scale up to fill VRAM.

### 9.3 Checkpointing and resume
- Save a checkpoint every 5 minutes **and** at every pause, every duty-cycle break, on Ctrl+C (SIGINT/SIGTERM handlers) and on any hard stop.
- Atomic writes: write to `*.tmp`, then rename. Keep the last 3 checkpoints per run.
- A checkpoint includes model/ES state, optimiser state, RNG states (Python, NumPy, torch CPU/GPU), iteration counters, the seed schedule position and the config hash.
- `run_queue.py` reads a list of experiment configs, **skips runs already marked complete** in `results/runs.csv`, and resumes half-finished runs from their latest checkpoint. Restarting the laptop and running the same command again must just continue.

### 9.4 Rules for Claude Code during development
- Tests and smoke runs must use tiny settings (small B, few iterations) and finish in under ~60 seconds each.
- **Never start a run expected to take more than 20 minutes without asking Talha first.** Print an estimate (from a short timing probe) and the exact command, and let Talha start it himself with `scripts/run_queue.py`.
- Don't run GPU jobs in parallel with each other.
- Print a short reminder before the first long run: plug the laptop in, keep it on a hard flat surface or a cooling stand, and keep the vents clear.
- Log temperatures to `results/thermal_log.csv` (timestamp, GPU °C, CPU °C, GPU util, state). It doubles as a fun "keeping my laptop alive" chart in the blog.
- Don't change system power settings, fan curves or GPU power limits. Laptop GPUs often don't allow it, and it's Talha's call. Suggest it only as an option.

---

## 10. Experiments

Every experiment is a YAML config in `configs/` and produces CSVs in `results/` and figures in `figures/`.

### Evaluation protocol (shared)
- 1,000 games per (model, board size), using a **fixed evaluation seed list** that is never used in training.
- Metrics: win rate, mean fill fraction, median length, mean steps per food, death causes (wall / self / starvation).
- **"Mastered"** = win rate ≥ 90%. If no small model reaches 90% on a board size within the compute budget, report mean fill as the main metric for that board and say so honestly.

### Compute budget
- Before launching the queue, estimate the total GPU time (including cooling breaks) from short timing probes and show Talha a table: experiment, number of runs, estimated time.
- Size sweeps so the core experiments (E0–E4, E8, and the human baseline) fit comfortably. Everything else is optional and runs only if time allows.

### E0: Arena and baselines
Benchmark throughput. Evaluate random, greedy and Hamiltonian on all board sizes.

### E1: Reference models
`mlp_h64` on `ALL` features, trained with ES (and PPO, if budget allows), for N = 6, 8, 10, 12. This gives the ceiling for the rest of the study.

**Scope check after E1:** if the reference can't reach a reasonable fill on 10×10 or 12×12, drop those sizes from later sweeps and focus on the boards that work. Document the decision.

### E2: Which inputs matter (importance)
For the best reference model per board:
1. **Scramble test (permutation importance):** for each feature, and separately for each group, replace it with shuffled values (across the batch) during evaluation. Measure the drop in mean fill and win rate. Use several repeats for confidence intervals.
2. **Remove and retrain:** for each group, and for the top individual features, retrain without it (shorter budget) and measure the drop.
3. **Gated model:** train the gated variant with an L1/L0 gate penalty at a few penalty strengths. Record which inputs survive.

Output: ranked bar charts with the decoys highlighted, plus a table of agreement between methods.

### E3: Elimination ladder
Starting from `ALL` (or `NO_VIEW` if `ALL` is too slow), repeatedly remove the least important remaining feature or group and retrain (short budget, warm start allowed), down to 1 input. Record performance at every step.

Output: "performance vs. number of inputs" curves, one line per board size, with the cliff point marked. The minimal input set per board size goes in a table.

### E4: The map (inputs × model size)
Grid: input sets from the elimination ladder (e.g. 55, 31, 16, 8, 6, 4, 3, 2 inputs) × model ladder (`linear`, h2 … h64). Train each cell with ES. Train PPO for a subset of cells if budget allows.

Output: a heatmap per board size of mean fill and win rate, with the "smallest mastered" frontier drawn on top. Label the axes with parameter count and bytes.

### E5: Human baseline
- Talha plays a set of games per board size (for example, 10 games each on 6×6, 8×8 and 10×10), using the website or `scripts/play_human.py`. Use fixed seeds from the evaluation list.
- Record fill fraction, length, wins and steps in `results/human_baseline.csv`.
- Compare against the tiny models in a chart: "smallest model that beats this human, per board size". Be honest: one human isn't "humans", so frame it as "me vs. the tiny AI".
- If Talha hasn't played yet when the analysis runs, leave the section clearly marked as pending in the draft and ask him to play.

### E6: Sudden jump
For one board size, plot win rate against parameter count (with fine steps in H) for the minimal input set. Is mastery gradual or a sharp switch?

### E7: Evolution vs. PPO
Same cells (a subset of E4), both methods, same wall-clock budget. Report win rate per method and training time.

### E8: Inside the smallest winner
For the smallest mastered model:
- Its weights as a small diagram (inputs → hidden → actions), with line thickness showing weight size.
- A decision map: for 2D slices of its inputs (e.g. `food_side` × `danger_F`), which action it picks.
- Short gameplay clips (GIF or MP4, rendered with matplotlib or PIL) comparing it with the Hamiltonian and greedy baselines.

### E9: Teacher and student
Take cells that failed in E4 (too small or too few inputs). Retrain them with distillation from the E1 teacher. Did they cross the mastery line?

### Priority order
Run in this order: E0 → E1 → E2 (scramble test first) → E3 → E4 (smaller boards first) → E8 → E5 → E6 → E7 → E9. The blog can ship with E0–E5 and E8; mark anything not run as "next steps".

---

## 11. The case study / blog post

### 11.1 Voice and style
- Written in **Talha's voice, first person**, as an engineer sharing a learning project. Warm, curious, plain language.
- Explain every term the first time it appears (reinforcement learning, evolution strategies, parameter, feature) in one simple sentence.
- Short paragraphs. Concrete numbers. Honest about what didn't work. Failures and surprises are part of the story.
- No hype words ("revolutionary", "game-changing"), no filler, no robotic phrasing.
- **Every number in the post must come from `results/`.** No placeholders in the final version. If something wasn't run, say so.
- **Choose the title and hook from the actual results.** Pick the most surprising or interesting real finding (for example, how small the smallest master turned out to be, which input mattered most, or a surprising decoy result). Offer Talha 3 title options to choose from.

### 11.2 Outline
1. **Hook:** the most interesting real finding in one or two lines, plus an animated GIF of a tiny AI playing.
2. **Why I did this:** a short personal intro. I spend my days on GPU and LLM systems, and wanted to learn RL and see how little intelligence a game really needs.
3. **The question:** smallest model, fewest inputs, which inputs matter.
4. **How I built the arena (the "emulation" section):**
   - Simulating thousands of Snake games at once on one laptop GPU with PyTorch tensors.
   - A diagram of the batched state (board tensors → features → tiny brains → actions → step).
   - The throughput benchmark chart (games per second vs. number of parallel games).
   - Determinism and parity: the same seed gives the same game in Python, PyTorch and JavaScript, and how I tested that.
   - Keeping the laptop alive: the thermal guard, cooling breaks, checkpoints, and the temperature-log chart.
5. **The 55 inputs:** what the AI could see, with a small illustrated board showing the rays, the local view, food and tail. Explain the decoys.
6. **Two ways to learn:** evolution vs. PPO, in plain words, with a small illustrated explainer.
7. **Results:**
   - Which inputs matter: the ranked bar chart, decoys at the bottom.
   - The elimination ladder and the cliff.
   - The map: inputs × model size heatmap with the frontier, in parameters and bytes.
   - Do bigger boards need different inputs?
   - Me vs. the tiny AI.
   - The sudden jump, evolution vs. PPO, teacher and student (whichever were run).
8. **Inside the tiniest winner:** weight diagram, decision map, side-by-side gameplay against the baselines.
9. **What surprised me:** 3–5 honest bullet points.
10. **Limitations:** one game, small boards, a fixed feature menu, one human player, a limited compute budget.
11. **Try it yourself:** a link to the demo, the repo and the reproduction steps.

### 11.3 Figures checklist
| # | Figure | Source |
|---|---|---|
| F1 | Arena diagram | Hand-made SVG |
| F2 | Gameplay GIF of the tiniest winner | E8 |
| F3 | Throughput vs. batch size | E0 |
| F4 | Thermal log over a long run | `thermal_log.csv` |
| F5 | Illustrated feature board | Hand-made or matplotlib |
| F6 | Feature importance bars, decoys highlighted | E2 |
| F7 | Elimination ladder curves | E3 |
| F8 | Inputs × size heatmap with frontier | E4 |
| F9 | Me vs. the tiny AI | E5 |
| F10 | Win rate vs. parameter count | E6 |
| F11 | ES vs. PPO | E7 |
| F12 | Weight diagram and decision map | E8 |
| F13 | Teacher-student before/after | E9 |

Style: one consistent colour palette, readable fonts, light and dark friendly (SVG). Every chart gets a one-sentence takeaway caption written in plain language.

---

## 12. GitHub Pages site: human vs. AI

### 12.1 The game page (`index.html`)
- Two boards side by side (stacked on mobile): **You** and **AI**, with the AI's size shown in parameters and bytes.
- Both boards use the **same seed**, so the food appears in the same random sequence. Show the seed and a "new game" button.
- Controls: arrow keys and WASD, swipe on mobile, pause with space.
- Options:
  - **Opponent:** a dropdown of exported models: the smallest master per board size, a few points along the size ladder, plus the Hamiltonian baseline for fun.
  - **Board size:** limited to the sizes the chosen model was trained for.
  - **AI speed slider:** from "human-like" (matches your speed) to "fast".
- **Live brain view:**
  - Probability bars for left / straight / right.
  - The model's input values lighting up live, labelled in plain words ("danger ahead", "food is left").
- End-of-game summary: who filled more of the board, length, steps, plus a "share result" text snippet.
- Optional: a "record my games" toggle that saves the human's results locally (download as CSV), so Talha can produce `human_baseline.csv` from the site.
- A link to the blog post, plus a short "how this works" section under the boards.

### 12.2 Implementation
- Vanilla JS modules: `rng.js` (same hash as Python), `game.js` (same rules as Section 5), `features.js` (only the features the exported models use, plus whatever the brain view needs), `policy.js` (a tiny forward pass from JSON weights).
- Model JSON format: `{name, board_sizes, feature_names, layers: [{W, b, activation}], param_count, weight_bytes, metrics}`. Keep it human-readable and tiny.
- **Parity:** the JS must reproduce the Python test vectors exactly (Section 6.2). Include a Node script for it and mention it in the README.
- No external dependencies needed for the game. Accessibility: keyboard-playable, visible focus, colour-blind-safe colours, text labels next to colours.
- Deploy from `/site` (or `/docs`) via GitHub Pages. Add instructions to the README.

---

## 13. Build order

Work through these phases in order. Move fast on code; let the training queue run in the background under the safety rules.

| Phase | Work | Done when |
|---|---|---|
| 1. Foundation | Repo scaffold, `rng`, reference env, batched env, `safety.py` (thermal guard, checkpoints, duty cycle) | Env parity tests pass; the thermal guard logs temperatures |
| 2. Inputs and baselines | All 55 features (batched and reference) plus parity, arena benchmark, baselines (E0) | E0 CSV and figure; feature parity passes |
| 3. Training | Model ladder, ES, PPO, evaluation protocol, distillation, `run_queue.py` with resume | A small ES model masters 6×6; kill-and-restart resumes correctly |
| 4. Experiment queue | Configs for E1–E9; timing probes; budget table for Talha | Talha approves and starts the queue |
| 5. Website | Game, brain view, model export, JS parity, human-results recording | Site works locally with a smoke-test model |
| 6. Analysis | `make_figures.py`, E8 visuals, tables | All figures regenerate from CSVs |
| 7. Write-up | `blog/post.md`, `blog.html`, README, 3 title options | Post uses only real numbers |
| 8. Launch | Deploy GitHub Pages, final checks | Live demo URL; post ready to publish |

Phases 5–7 can be built while the experiment queue runs, using early results; fill in the final numbers when the queue finishes.

---

## 14. Definition of done

- [ ] `pytest` passes, including env and feature parity (Python ↔ PyTorch) and JS parity (via Node).
- [ ] Every long run went through the thermal guard; `thermal_log.csv` exists; no run exceeded the hard limits.
- [ ] Killing any run and re-running `run_queue.py` resumes without losing more than ~5 minutes of work.
- [ ] `results/` holds the CSVs behind every figure; `make_figures.py` regenerates every figure from them.
- [ ] The README has a headline figure, a demo link, a blog link and reproduction steps.
- [ ] The GitHub Pages site is live: two boards, same seed, a model dropdown, the brain view, mobile controls.
- [ ] `blog/post.md` contains only real numbers, has every figure in the checklist (or notes which were skipped and why) and reads like a person wrote it.
- [ ] Decoy inputs rank at the bottom of every importance method, or the blog explains why not.

---

## 15. Questions Claude Code should ask Talha before starting

1. Repository name and license (default MIT)?
2. Operating system (Linux or Windows)? This decides CPU temperature support and the setup commands.
3. Is `nvidia-smi` working, and does `pynvml` read the GPU temperature?
4. Are the default thermal thresholds and duty cycle fine, or should they be stricter?
5. Should the site live in `/site` (deployed via a GitHub Action) or in `/docs` (GitHub Pages' simplest option)?
6. Is it OK to use `torch.compile` if it works, or keep everything eager for simplicity?
