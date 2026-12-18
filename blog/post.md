# TITLE_PENDING

HOOK_PENDING

![The tiniest winner playing next to two hand-written strategies](../figures/F2_gameplay_n6.gif)

*GIF_CAPTION_PENDING*

## Why I did this

I spend my days on GPUs: custom CUDA kernels, profiling, LLM inference engines. Most of that work is about making very large models run fast. I wanted a side project that pulled in the opposite direction, and that taught me something I don't do at work: reinforcement learning, evolution strategies, and careful experiment design.

So I asked a small question: **how little does an AI need to play Snake well?** How small can its "brain" be, how few pieces of information can it be given, and which of those pieces actually matter?

Snake is a good test because it's simple to describe but not simple to master. Eating food is easy. Filling the whole board without trapping yourself in your own tail is not.

## The question, made precise

- **The game.** Snake on an N×N board (I used 6×6, 8×8 and 10×10). The snake starts with length 3. Each step it can turn left, go straight or turn right. Eating grows it by one. It dies if it hits a wall or itself, or if it goes 2·N² steps without eating (so it can't circle forever). It *wins* if it fills the board.
- **The brain.** A tiny neural network: a few numbers go in, three scores come out (left, straight, right), and the snake takes the highest. A *parameter* is one learned number inside the network. I report size as parameter count, and as bytes (4 bytes per parameter, plain 32-bit floats, no compression tricks).
- **The inputs.** The network never sees the board. It only sees a menu of up to 55 hand-made numbers (I call them *features* or *inputs*), like "is there danger ahead?" or "is the food to my left?".
- **Scoring.** Every model plays the same 1,000 evaluation games per board size, with seeds never used in training. I report *fill* (how much of the board the snake covered when the game ended), *win rate* (games where it filled the board), and *steps per food* (how quickly it eats).

I deliberately use several "mastery" levels instead of one: mean fill ≥ 50%, ≥ 75%, ≥ 90%, and win rate ≥ 90%. A single strict threshold would hide most of the interesting structure.

## How I built the arena

Training these models means playing *millions* of games. Playing them one at a time in Python would take days, so the first real piece of work was a **batched arena**: thousands of Snake games advancing together, as PyTorch tensors on the laptop GPU.

ARENA_DIAGRAM_PENDING

### One tensor for the whole body

The trick that made it simple: instead of storing the snake as a list of cells, every game keeps an N×N grid where each body cell holds *how many steps until it becomes free*. The tail is 1, the head is the snake's length, empty cells are 0. Moving forward is then just "subtract 1 from every positive cell, write the length at the new head". Eating is "skip the subtraction". The tail is simply wherever the grid equals 1. No lists, no loops over games: one step for 16,000 games is a handful of tensor operations.

### The GPU was mostly waiting

My first version ran at about the same speed whether it simulated 64 games or 16,384. That's the signature of a *launch-bound* program: each step was dozens of tiny GPU operations, and the GPU spent its time waiting for Python to send the next one, not doing work.

Two fixes, both plain PyTorch:

1. **Vectorise the inputs.** Compute all 24 cells of the local view, or all three directions of a ray, in one batched gather instead of a Python loop. That was 2.8× faster on its own.
2. **`torch.compile`.** It fuses those small operations into a few GPU kernels. On my RTX 2070 (an older Turing card) it just worked, and gave another big jump.

![Game steps per second vs. number of games simulated at once](../figures/F3_throughput.svg)

*THROUGHPUT_CAPTION_PENDING*

### Same seed, same game, in three languages

Every random choice (where food appears, the decoy inputs below) comes from one small 32-bit hash function, written identically in Python, PyTorch and JavaScript. Food appears on the *k*-th empty cell, where *k* is the hash of the game's seed and the food counter. So a seed fully determines a game, in every implementation.

I tested this hard, because a fast simulator that's subtly wrong is worse than a slow one:

- a plain-Python reference game (slow, easy to read) is the source of truth;
- the batched PyTorch arena must match it **step by step**: same head, body, food, rewards, deaths, on both CPU and the compiled GPU path;
- all 55 inputs must match to within 10⁻⁶;
- the website's JavaScript replays games recorded in Python and must reproduce every state, input and decision.

### Keeping the laptop alive

This all ran overnight on a thin laptop, so thermals were a hard constraint, not an afterthought. Every training loop goes through a small guard that polls the GPU and CPU temperatures every five seconds:

- **pause** when the GPU passes 75 °C or the CPU's 30-second average passes 85 °C, and wait until it cools;
- **emergency stop** (save and exit) at 82 °C on the GPU or 97 °C on the CPU;
- a **5-minute cooling break every 15 minutes**, and a throttle that keeps the average load around 65%;
- a **checkpoint every 4 minutes** and at every pause, so a crash, a hot stop or a closed lid costs at most a few minutes of work. A supervisor restarts the queue after a hot stop, once the laptop has fully cooled down.

The first thing the guard caught was me. `torch.compile` compiles kernels on every CPU core by default, and it pushed the CPU to 97 °C within seconds. I limited compilation to one thread. I also told CUDA to let the CPU *sleep* while it waits for the GPU, instead of busy-spinning: that cut the CPU time spent waiting from 100% of a core to about 3%, for about 3% lower speed.

![Temperatures over the overnight run](../figures/F4_thermal.svg)

*THERMAL_CAPTION_PENDING*

## The 55 inputs

Everything is measured *relative to the snake's heading*: "forward", "left" and "right", not north/south/east/west. That's why the absolute heading isn't an input: in this frame it's redundant.

| Group | Inputs | What they say | Cost tier |
|---|---|---|---|
| Danger | 3 | Would moving forward / left / right kill me right now? | local |
| Rays | 6 | Distance to the wall, and to my own body, in each direction | geometry |
| Food | 6 | Where the food is (ahead/behind, left/right, distance), and which moves bring me closer | geometry |
| Free space | 3 | If I move this way, how much of the empty board can I still reach? (flood fill) | **search** |
| Tail | 6 | Where my tail is, and whether I can still reach it after each move (flood fill) | geometry / **search** |
| Self | 4 | My length, how hungry I am, my row and column | local / geometry |
| Local view | 24 | A 5×5 window around my head: blocked or free | local |
| Decoys | 3 | Pure noise: a fresh random number each step, Gaussian noise, a per-game constant | — |

Two design choices matter for the results:

- **The decoys** carry no information at all. Any honest importance test must rank them at the very bottom. If it doesn't, the test (or my code) is broken.
- **The cost tiers.** The "free space" and "tail reachable" inputs run a flood fill, which is a small search over the board. That's a piece of *planning* done for the network before it ever sees the numbers. So "the AI is tiny" can be a little misleading if the inputs are doing the thinking. I tagged every input with a tier (local, geometry, search) and kept a whole set of experiments that **ban the search tier**.

Some inputs overlap on purpose (e.g. "food is ahead" and "food ahead/behind" say similar things). Overlap is realistic, and it's exactly what confuses importance tests, as you'll see.

## Two ways to learn

**Evolution strategies (ES).** Take the current network, make 128 slightly jittered copies of it, let each play a few games, and nudge the original toward the copies that did well. No gradients through the game, no reward bookkeeping, just "try variations, keep what works". It's embarrassingly parallel, which suits the batched arena perfectly. I used antithetic pairs (each jitter is also tried in reverse), rank-based scoring, and Adam on the update.

**PPO** (proximal policy optimization) is the standard reinforcement-learning workhorse. The network plays, gets rewards (+1 for eating, −1 for dying, +5 for winning), and a second "critic" network learns to predict how good each situation is. The policy is then pushed toward actions that turned out better than the critic expected. The critic is only a training aid: when I report a PPO model's size, I count only the policy, the part that actually plays.

One more trick for speed: because the arena is launch-bound, simulating more games per step is nearly free. So I train **many models at once in one batch**: every model is padded to the same shape, with unused inputs and neurons masked out. One GPU job trains a whole row of the results map (7 model sizes × 3 seeds), plus the importance experiments, in parallel.

RESULTS_PENDING
