<!-- Title options (pick one):
  1. 124 bytes that win at Snake (and why the inputs matter more than the brain)
  2. How small can a Snake AI be? 31 numbers and one good question
  3. Tiny Snake brains: an overnight study of how little an AI needs
-->
# 124 bytes that win at Snake

A neural network with **31 parameters (124 bytes of weights)** wins 98% of its games of Snake on a 6×6 board. A plain linear model with 33 parameters wins 99.5%. Both lean on one clever input: a small search that answers *"if I go this way, can I still reach my own tail?"*. Take that search away, and a 150-parameter linear model still learns to win 96 to 98% of games, as long as you train it about eight times longer. My first, shorter run said it couldn't. And the recipe scales: on an 8×8 board, the same 33-parameter model with the same 10 inputs wins 97.5% of games.

This is an overnight study, on one laptop GPU, of how small a Snake AI can be, how little information it needs, and which pieces of information actually matter. Everything here is reproducible from [the repo](https://github.com/talhatahir-10xe/tiny-snake-brains), and you can [play against the models in your browser](index.html).

![The tiniest winner playing next to two hand-written strategies](../figures/F2_gameplay_n6.gif)

*The 31-parameter network (left), the greedy strategy (middle) and the Hamiltonian cycle (right) playing the same 6×6 game (every 2nd step shown; the animation ends on the final position). Greedy is fastest and traps itself; the cycle always wins but ignores the food; the tiny network follows its tail and wins.*

## Why I did this

I spend my days on GPUs: custom CUDA kernels, profiling, LLM inference engines. Most of that work is about making very large models run fast. I wanted a side project that pulled in the opposite direction, and that taught me something I don't do at work: reinforcement learning, evolution strategies, and careful experiment design.

So I asked a small question: **how little does an AI need to play Snake well?** How small can its "brain" be, how few pieces of information can it be given, and which of those pieces actually matter?

Snake is a good test because it's simple to describe but not simple to master. Eating food is easy. Filling the whole board without trapping yourself in your own tail is not.

## The question, made precise

- **The game.** Snake on an N×N board (models trained on 6×6 and 8×8; the hand-written baselines also on 10×10 and 12×12). The snake starts with length 3. Each step it can turn left, go straight or turn right. Eating grows it by one. It dies if it hits a wall or itself, or if it goes 2·N² steps without eating (so it can't circle forever). It *wins* if it fills the board.
- **The brain.** A tiny neural network: a few numbers go in, three scores come out (left, straight, right), and the snake takes the highest. A *parameter* is one learned number inside the network. I report size as parameter count, and as bytes (4 bytes per parameter, plain 32-bit floats, no compression tricks).
- **The inputs.** The network never sees the board. It only sees a menu of up to 55 hand-made numbers (I call them *features* or *inputs*), like "is there danger ahead?" or "is the food to my left?".
- **Scoring.** Every model plays the same 1,000 evaluation games per board size, with seeds never used in training. I report *fill* (how much of the board the snake covered when the game ended), *win rate* (games where it filled the board), and *steps per food* (how quickly it eats).

I deliberately use several "mastery" levels instead of one: mean fill ≥ 50%, ≥ 75%, ≥ 90%, and win rate ≥ 90%. A single strict threshold would hide most of the interesting structure.

## How I built the arena

Training these models means playing *millions* of games. Playing them one at a time in Python would take days, so the first real piece of work was a **batched arena**: thousands of Snake games advancing together, as PyTorch tensors on the laptop GPU.

![One step of the batched arena](../figures/F1_arena.svg)

### One tensor for the whole body

The trick that made it simple: instead of storing the snake as a list of cells, every game keeps an N×N grid where each body cell holds *how many steps until it becomes free*. The tail is 1, the head is the snake's length, empty cells are 0. Moving forward is then just "subtract 1 from every positive cell, write the length at the new head". Eating is "skip the subtraction". The tail is simply wherever the grid equals 1. No lists, no loops over games: one step for 16,000 games is a handful of tensor operations.

### The GPU was mostly waiting

My first version ran at about the same speed whether it simulated 64 games or 16,384. That's the signature of a *launch-bound* program: each step was dozens of tiny GPU operations, and the GPU spent its time waiting for Python to send the next one, not doing work.

Two fixes, both plain PyTorch:

1. **Vectorise the inputs.** Compute all 24 cells of the local view, or all three directions of a ray, in one batched gather instead of a Python loop.
2. **`torch.compile`.** It fuses those small operations into a few GPU kernels. On my RTX 2070 (an older Turing card) it just worked. Together, one step with all 55 inputs went from about 11.7 ms to about 1.1 ms.

![Game steps per second vs. number of games simulated at once](../figures/F3_throughput.svg)

*Game steps per second on 8×8 (log scales). With all 55 inputs and 16,384 games at once, the compiled GPU path does 2.6 million game steps per second: 2.4× the same code without `torch.compile` (1.1 M), and about 45× the CPU (59 k at 4,096 games). Without the flood-fill inputs it's 25 M/s; the bare game rules alone run at 46 M/s. The flood fills (repeat a spreading step until nothing changes, for each possible move) are by far the most expensive part.*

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

The second thing it caught was the GPU's speed. This laptop's GPU goes from 64 °C to 80 °C in about five seconds at full load, faster than one training iteration. Pausing *between* iterations always reacted too late: in the first 40 minutes the job spent 52% of its working time paused, and once it touched the 82 °C limit and stopped itself (losing nothing, thanks to the checkpoints). The fix was a **pacer inside the game loop**. Every 16 game steps it checks the latest GPU and CPU temperatures (read every half second) and sleeps just enough to hold a target duty cycle, lower the hotter it gets. After that, the GPU settled at a steady 60 to 72 °C, hot pauses fell from 52% of working time to 18%, and to almost none once I retuned it, and training got *faster* in wall-clock terms, because it no longer stopped and restarted.

| | time paused (hot) | GPU mean / 95th pct / max |
|---|---|---|
| pausing between iterations only | 52% | 68.7 / 78 / 82 °C (one emergency stop) |
| with the in-loop pacer (cautious table) | 18% | 59.6 / 69 / 72 °C |
| pacer retuned (08:00 to the end, 14:03) | 0.4% | 66.5 / 72 / 82 °C (one spike, see below; 77 °C max after the fix) |

![Temperatures over the overnight run](../figures/F4_thermal.svg)

*Temperatures through the night (30-second averages). Grey: the scheduled 5-minute break every 15 minutes; orange: paused because something was too hot. Before 06:55, the guard could only pause between iterations, so the GPU sawed up and down against its limit. The first pacer was too cautious (GPU in the 50s, training at half speed); after retuning at 08:00 the GPU sits flat at about 70 °C with no hot pauses. The orange CPU block around 07:05 was my own mistake: a CPU-heavy analysis script I started next to training. I did it once more at 10:09 (a short spike to 96 °C while a job was compiling), after which every analysis script ran through a small wrapper that freezes it whenever the CPU passes 75 °C.*

One more gap showed up at 08:54. The final evaluation of a big job (84 models × 1,000 games, with flood fills) is one long loop with no iteration boundaries, so the pause logic never ran, and the pacer alone let the GPU climb to 82 °C for about a minute. Now the pacer itself also *holds* the loop whenever the GPU reaches 75 °C (or the CPU 92 °C), until it's 6 °C cooler.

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

## Results

### Three reference players

Before any learning, three hand-written players set the scale, each scored on the same 1,000 evaluation games per board:

| 6×6 | mean fill | win rate | steps per food | how it dies |
|---|---|---|---|---|
| Random moves | 9% | 0% | 41 | hits a wall (99.6%) |
| Greedy (step toward the food, avoid instant death) | 43% | 0% | **4.9** | traps itself (98.4%) |
| Hamiltonian cycle (a fixed route through every cell) | **100%** | **100%** | 9.0 | never |

![Baselines on every board size](../figures/F0_baselines.svg)

Greedy is the fastest eater and the worst planner: it walks into its own body as soon as the snake is long. The Hamiltonian cycle never loses, but it has no idea where the food is; it simply follows the same loop forever. A learned player is interesting if it can beat greedy's survival *and* the cycle's efficiency.

### 1. With the right inputs, a 168-number brain wins 98% of 6×6 games

I trained seven model sizes, from a plain linear model (no hidden layer) to 64 hidden neurons, three seeds each, all with the full menu of 55 inputs. 43 models trained in a single GPU job, in 168 generations.

| model | parameters | bytes | best fill | median fill (3 seeds) | seeds ≥ 90% fill | best win rate |
|---|---|---|---|---|---|---|
| h2 | 121 | 484 | 95.1% | 79.5% | 1 / 3 | 51.0% |
| linear | 168 | 672 | 99.5% | 98.8% | 3 / 3 | 98.1% |
| h4 | 239 | 956 | 91.9% | 89.2% | 1 / 3 | 50.4% |
| h8 | 475 | 1,900 | 99.1% | 98.0% | 2 / 3 | 97.0% |
| h16 | 947 | 3,788 | 97.0% | 94.6% | 2 / 3 | 86.9% |
| h32 | 1,891 | 7,564 | 98.8% | 97.8% | 3 / 3 | 92.7% |
| h64 | 3,779 | 15,116 | 99.4% | 99.2% | 3 / 3 | 97.3% |

*h2 has fewer parameters than "linear" because two hidden neurons are cheaper than 55 direct connections to each of the 3 outputs.*

![Learning curves, one panel per model size, one line per seed](../figures/curves_core_n6.svg)

*Each line is one training run (seed). Some runs of the small models stall at about half the board; others of the same size go on to win.*

Three things stood out:

- **Size barely matters here.** The *linear* model, 168 parameters (672 bytes), filled 99.5% of the board on average and won 98.1% of the test games. The 3,779-parameter model did no better.
- **Failures are bad luck, not small brains.** One seed each of h2, h8 and h16 got stuck around 50% fill, dying by running into itself, while other seeds of the same size won. That's an optimisation trap, not a capacity limit. So from here on I report how many seeds reach a level, not just the best one.
- **They survive like the cycle, but aren't faster than it here.** The winning models need 8 to 16 steps per food; the Hamiltonian cycle needs 9.0. On a board this small, the fixed loop is already close to efficient, so there's little to gain. (Greedy eats every 4.9 steps, and never wins.)

The obvious suspicion: the inputs include flood fills, i.e. a small search is already done for the network. Most of the rest of this study is about how much of the "intelligence" lives there.

### 2. Which inputs matter? Three tests that disagree in useful ways

**Scramble test.** Take a trained model and, during play, shuffle one input across the 500 games being played at once, so it carries realistic values that belong to the wrong game. Measure how much the score drops (score = mean fill + win rate, so 0 to 2). I ran it on the three biggest models, twice each.

![Scramble importance on 6×6](../figures/F6_importance_n6.svg)

*Drop in score when one input (left) or a whole group (right) is scrambled. Lines show the spread over 3 models × 2 repetitions. Decoys in orange.*

The decoys came last: 49th, 51st and 54th of 55, and the decoy group's drop was −0.005 ± 0.009, i.e. zero. That's the sanity check passing. The top three inputs are "can I still reach my tail if I go ahead / left", and "is the food straight ahead". The most useful *search* input is tail reachability, not the "how much free space" flood fill, which barely matters (0.12).

**Remove and retrain.** Scrambling asks "what does this trained model rely on". The harder question is "what does the problem need", so for each group I trained new models without it (2 seeds each).

![Remove and retrain on 6×6](../figures/F6b_remove_retrain.svg)

*Each dot is one retrained model (two seeds on 6×6, one on 8×8). The grey band is the spread of the all-input models with the same size. The 8×8 panel is discussed in section 7.*

This plot taught me the most about honest reporting. Removing the decoys, which carry nothing, still gave one seed 0.95 and the other 1.94. With two seeds, anything inside that range is noise. Only two groups are clearly needed: **food** (0.29 without it: the snake survives but has no idea where to go) and **tail** (0.84 and 0.93, almost no wins). Removing the 5×5 view made both seeds slightly *better*: fewer inputs, an easier search for the optimiser.

**Let the AI choose (gating).** Each input gets a learned on/off dial, and training pays a penalty for every dial left on. With a strong penalty, models kept only 17 or 18 of the 55 inputs at 94 to 96% fill.

![Gated inputs on 6×6](../figures/F6c_gated.svg)

But the dials didn't single out the decoys: one model kept all three. With evolution strategies the penalty's pull is tiny next to the noise of game outcomes, so the dials drift instead of closing. I'd trust gating more with gradient-based training.

**Are the decoys secretly useful?** In one gated model a decoy had the 4th-largest weight. My first thought was that a fresh random number could help a memoryless player break out of loops. I tested that directly by fixing each decoy to a constant (a shuffle can't test this: shuffled noise is still noise). The score changed by at most 0.01. The large weights cancel out further along. **Weight size is a poor importance measure; behaviour tests are not.**

### 3. How few inputs are enough? Remove them one batch at a time

The elimination ladder: start from a trained model with all 55 inputs, rank its inputs with the scramble test, keep the top *k*, retrain (starting from the previous model, two seeds), and repeat with smaller *k*.

![The elimination ladder on 6×6](../figures/F7_ladder.svg)

| inputs kept | mean fill | win rate | which ones (from 6 down) |
|---|---|---|---|
| 55 | 98.8% | 92.7% | all |
| 24 | 99.7% | 98.8% | |
| 16 | 99.6% | 97.9% | |
| 10 | 99.7% | 98.5% | |
| **6** | **99.3%** | **93.5%** | danger on the right, food is ahead, hunger, can I still reach my tail if I go ahead / left / right |
| 4 | 87.3% | 52.7% | food is ahead + tail reachable ahead / left / right |
| 3 | 87.3% | 52.7% | food is ahead + tail reachable ahead / right |
| 2 | 9.8% | 0% | food is ahead + tail reachable right |
| 1 | 9.8% | 0% | food is ahead |

**Six inputs are enough to win 93.5% of 6×6 games.** Three of the six are the flood fills that ask "if I move this way, can I still reach my own tail?". For a tiny network, that one question carries most of the intelligence: following your tail is a known safe strategy (the tail always moves out of the way), and it also covers "danger" for free, because moving into a wall leaves the tail unreachable. (Section 5 shows a network *can* learn to do without it, but it takes more parameters and far more training.)

Then the ladder does two odd things. The 4- and 3-input models score *exactly* the same, to the decimal. And at 2 inputs the score collapses to 9.8%, the level of random play.

### 4. When the network is just a lookup table, try every lookup table

With three yes/no inputs there are only 2³ = 8 possible situations, and the network chooses one of 3 moves in each. So however many neurons it has, it can only ever be one of 3⁸ = **6,561 possible players**. That's few enough to play *every one of them*, at the same time, on the GPU, which took 13 seconds.

![Every possible player for tiny input sets](../figures/F7b_exhaustive_n6.svg)

*Blue: the best of all possible players for that input set. Orange ring: what the ladder's training found (warm-started from the step before). Green diamond: the same inputs trained from scratch in the map below (best seed). From scratch, training reaches the optimum every time.*

- **For the 3-input set, ES found the exact optimum.** The best of all 6,561 players fills 87.3% and wins 52.7%, the same numbers on the same 1,000 test games as the trained network. It is the same player. That also explains the tie with 4 inputs: the 4-input model had already stopped using "tail reachable left".
- **For 2 and 1 inputs, the ladder's training failed.** The best 2-input player fills 34.8% and the ladder got 9.8%; with 1 input, 22.0% vs 9.8%. With so few yes/no inputs, nudging the weights almost never changes any of the 2 or 4 decisions. If the starting weights (inherited from the previous step) sit on a bad plateau, every jittered copy plays identically and ES has nothing to follow. Trained from a fresh random start instead (the green diamonds, from section 5), ES found both optima. This was never a lack of information, just a bad starting point on a flat landscape.
- **No single kind of input works alone.** The best possible player using only the three danger inputs fills 11.7%: it survives but never finds food, so it starves. Only food direction: 29.2% (it eats, then traps itself). Only tail reachability: 11.7%. Combining *food* and *tail* is what works.

Was that just the ladder's lucky choice of inputs? To check, I ran the same brute force over **every** pair and **every** triple of the nine yes/no inputs (danger, food direction and tail reachability, each for ahead/left/right). That's 84 triples × 6,561 tables = 551,124 different players, about ten minutes of GPU time. The best triple anywhere is exactly the one the ladder kept, and its mirror image (tail reachable *left* instead of right) comes second. The best pair is the ladder's pair too. Without any tail-reachability input, the best three yes/no inputs reach only about 50% fill: one flood-fill question raises the ceiling from 50% to 87%.

The best 3-input player, written out in full:

```text
if the food is ahead and going ahead keeps my tail reachable:    go straight
elif turning right keeps my tail reachable:                      turn right
elif going ahead keeps my tail reachable:                        go straight
else:                                                            turn left
```

Four lines, eight situations, no neural network needed, and it wins more than half of all 6×6 games.

### 5. The map: inputs × model size, and is the flood fill doing the thinking?

The tail-reachability inputs are a search: before the network sees them, a flood fill has already explored the board. So "a 168-parameter network wins" is partly "a flood fill plus a 168-parameter network wins". To see how much, I trained the same model sizes on two input sets *without* any search:

- **No flood fills (49 inputs):** everything except free space and tail reachability. The network still gets danger, distances, food direction, its tail's position, its length and hunger, and the 5×5 window around its head.
- **Classic (6 inputs):** danger ahead/left/right + food ahead/left/right. These are the inputs most Snake-AI tutorials use.

I also retrained every model size from scratch on each of the ladder's input sets (16, 10, 6, 4, 3, 2 and 1 inputs), so they no longer depend on the ladder's warm start. Two seeds per cell, 98 models in all:

![The map on 6×6](../figures/F8_heatmap_n6.svg)

*Each cell: the share of the board filled and the win rate of the better of two seeds, with the parameter count in the corner. Rows above the white line are hand-made input sets; rows below are the ladder's. A yellow outline marks the smallest model in each row that wins at least 90% of games.*

**With the right 10 inputs, almost anything wins.** Every model size on the ladder's 10 inputs wins at least 98% of games with its better seed, from a 2-neuron network (31 parameters) up to h64 (899). A plain linear model on those 10 inputs, **33 parameters (132 bytes)**, won 99.5% of the test games with one seed and 92.8% with the other. These 10 inputs are: danger on the right, food ahead, tail reachable ahead/left/right, hunger, and four cells of the view around the head.

**Below 10 inputs, the hidden layer starts to matter.** On the ladder's 6 inputs, the linear model (21 parameters) fills 93% of the board but wins only 58 to 64%. It rarely crashes; it **starves** in 36 to 40% of games. Without a hidden layer it can circle safely, but it can't tell when to break the loop and go for the food. Four hidden neurons (43 parameters) are enough to win 94%.

**Training from scratch reaches the exhaustive optimum.** At 3 inputs, many runs land on exactly 87.3% fill and 52.7% wins, the best-possible lookup table from section 4. At 2 inputs, two runs reach the 2-input optimum (about 35% fill) that the ladder's warm start missed. The ladder's failure at 1 and 2 inputs was its warm start, not the optimiser.

**Seeds still matter.** Many cells have one seed near 100% and the other stuck around 40% fill (the same self-trap as in section 1). The heatmap shows the better seed; the frontier table in the repo lists both.

**Without flood fills, the map's first answer was wrong.** In the map, the no-flood-fill row looks clearly worse: 50 to 94% fill, and only one model (3,395 parameters) winning more than 25% of games. But those models got the map's short training budget (300 generations, population 64), and their curves were still climbing. So I retrained the 49-input set with eight times as many games played (up to 1,200 generations, population 128), five sizes, three seeds each:

![Short vs long training without flood fills](../figures/F8b_long_training_n6.svg)

*Hollow: the map's short training. Filled: the long rerun with eight times the budget. Blue: 49 inputs without flood fills. Orange: the classic 6 inputs. Star: the smallest model with flood-fill inputs that wins at least 90%.*

**All 15 long-trained models fill at least 99% of the board and win 96 to 99.8% of games.** That includes the plain linear model: **150 parameters, no search of any kind, 96 to 98% wins** across its three seeds. They are also quicker. The no-search winners need about 8 to 9.5 steps per food, slightly faster than the Hamiltonian cycle (9.0), while the tiny flood-fill models dawdle at 16 to 19.

So the flood fill is not where the intelligence has to live. A network can learn to stay out of traps from the 5×5 view around its head, its tail's direction and its hunger. What the flood fill buys is economy: it makes a **5× smaller network** possible (31 vs 150 parameters), it lets 3 yes/no inputs reach 87% fill, and it makes training far easier (winners appeared within the short budget). That is a real finding, and I'd have reported the opposite if I had stopped at the map. In this study, "this model can't do it" often turned out to mean "this model hasn't been trained enough yet".

**So what replaces the flood fill?** I ran the scramble test on two long-trained no-search models (the linear one and an h16):

![Scramble importance without flood fills](../figures/F6_importance_nosearch_n6.svg)

*Same test as section 2, on two models trained without any flood-fill inputs. The lines show the spread between the two models, which lean on somewhat different cells.*

They rely almost entirely on the cells right next to their head: "is the cell ahead blocked?" and the three danger inputs. Scrambling *any one* of them wipes out about 1.8 of the 2-point score. The decoys still come last (44th, 46th and 49th of 49).

Local cells can't tell you whether a move traps you three turns later, so how do these models avoid traps? I measured how *routine* their paths are: for every cell, how often the snake leaves it in the same direction, pooled over 200 games. A Hamiltonian cycle scores 1.0 by definition.

| model | same move per cell (all steps) | once the snake fills half the board |
|---|---|---|
| no flood fills, h16 (851 params) | 0.89 | **0.998** |
| no flood fills, linear (150 params) | 0.66 | 0.67 |
| flood fills, h2 (31 params) | 0.83 | 0.80 |
| flood fills, linear (33 params) | 0.85 | 0.82 |

The h16 model found the classic answer on its own: early on its path varies from game to game, but once the snake is long it settles into **a fixed route through every cell**, essentially a Hamiltonian cycle it learned rather than was given. The no-search linear model is the odd one: it stays adaptive throughout, yet still wins 96 to 98%.

**Classic inputs hit a wall that size can't fix.** From 21 parameters (linear) to 643 (h64), every classic model ends at 54 to 65% fill and none ever wins. And here, unlike the no-flood-fill set, longer training changes nothing: with the same eight-times budget, all 15 classic models end between 59% and 65% fill, and none wins more than 0.2% of games. Seven of them, from the linear model to h64, end on *identical* numbers: with six yes/no inputs there are only 64 situations, so very different networks converge to the same lookup table. It still beats the greedy baseline (43%), but it dies the same way, by trapping itself (93 to 99% of deaths). Six yes/no inputs simply don't contain the information needed to avoid traps, and more neurons don't help.

### 6. Inside the 31-parameter winner

The smallest network that wins at least 90% of 6×6 games has 10 inputs, one hidden layer of **2 neurons**, and 31 parameters. Here's all of it:

![The 31-parameter network](../figures/F12a_weights_n6.svg)

It wins 98.0% of the test games. The thickest lines come from the three tail-reachability inputs, the cell directly ahead, and hunger (steps since the last food). Two hidden neurons are enough because the inputs already did the hard part.

Can it be written as plain rules? I fitted a decision tree to the network's own choices (on games it played), then let the *tree* play. My first rule was to stop growing the tree once it agreed with the network on 99% of moves. That gave an 8-rule tree that agreed on 99.1% of moves and won only **49.6%** of games, half as many as the network. The 0.9% of moves where it disagreed were exactly the ones that decide a game: the rare moment when the tail is about to cut you off. So I changed the rule: grow the tree until it *plays* as well as the network.

![Agreement vs. playing strength](../figures/F12c_tree_curve_n6.svg)

*Grey: the share of the network's moves the tree copies. Blue: how often the tree wins when it plays by itself. Agreement passes 99% at 8 rules; playing strength needs 20.*

At **20 rules** the tree agrees with the network on 99.8% of moves and plays nearly as well: on the 1,000 test games it fills 99.0% of the board and wins **96.6%** (the network: 98.0%). Written as Python, it's 59 lines of nested `if`s ([results/e8_tree_n6.py](../results/e8_tree_n6.py)). Its first split is the whole strategy in miniature:

```python
if not tail_reachable_ahead:
    return "right" if tail_reachable_right else "left"
```

Everything else is about *when* to go for the food. Its only food input is "food is ahead", so it can't steer toward the food directly. While it isn't hungry, it goes straight whenever the cell ahead is free. Once it's hungry, it keeps turning right (when the cells there are clear) until the food lines up straight ahead, then goes for it.

### 7. A bigger board: 8×8

An 8×8 board has 64 cells instead of 36, and a full game is about three times longer, so every generation of training is slower. I gave the same seven model sizes (all 55 inputs, two seeds each) 45 GPU-minutes, about 150 generations.

| model | parameters | fill (seed 1 / seed 2) | wins (seed 1 / seed 2) |
|---|---|---|---|
| h2 | 121 | 41% / 75% | 0% / 0% |
| **linear** | **168** | 90% / **98.8%** | 7.5% / **93.7%** |
| h4 | 239 | 94% / 42% | 66% / 0% |
| h8 | 475 | 66% / 88% | 2% / 47% |
| h16 | 947 | 95% / 39% | 75% / 0% |
| h32 | 1,891 | 95% / 91% | 84% / 43% |
| h64 | 3,779 | 98% / 75% | 89% / 12% |

For comparison on 8×8: greedy fills 29% and never wins; the Hamiltonian cycle always wins, eating every 16 steps.

![Learning curves on 8×8](../figures/curves_core_n8.svg)

*One line per seed. Most runs were still improving when the budget ran out.*

The pattern from 6×6 holds, only noisier. **The linear model is again among the best**: 168 parameters, 93.7% of 8×8 games won with one seed. A bigger network doesn't give a better best model here; which seed you get matters more. Three of the seven sizes (h2, h4, h16) have a seed stuck in a self-trap around 40% fill, and most curves were still rising at the end, so these numbers are "after 150 generations", not limits. The best 8×8 model overall was an h32 trained with input gating: 99.8% fill, 98.0% wins.

The 8×8 remove-and-retrain runs (right panel of the figure in section 2; one seed each, so only big differences count) repeat the 6×6 story. Without food inputs the snake starves (17% fill). Without the tail group it never wins (66% fill, 0 wins). Without the 5×5 view it does *better* than with it (99.6% fill, 96.8% wins), just as on 6×6. The decoy control lands at 98.4% / 93%, right where the all-input models are.

The scramble test on 8×8 points at **the same four inputs as on 6×6**: "is the food ahead?" and "can I still reach my tail if I go ahead / left / right?", far above everything else (drops of 0.9 to 1.2, then 0.2 for the next input). The decoys' group drop is zero, though individually they rank 39th to 45th rather than last: one of the two 8×8 models I scrambled was weak (it fills 75%), which makes its rankings noisy.

**Does the 6×6 recipe carry over?** The cleanest test: take the exact 10 and 6 inputs the 6×6 ladder kept, and train tiny models on 8×8 from scratch, with no 8×8-specific selection at all (two seeds each, 30 GPU-minutes).

| inputs (chosen on 6×6) | model | parameters | fill (seed 1 / seed 2) | wins (seed 1 / seed 2) |
|---|---|---|---|---|
| 10 | h2 | 31 | 32% / 28% | 0% / 0% |
| 10 | **linear** | **33** | 33% / **99.5%** | 0% / **97.5%** |
| 10 | h4 | 59 | 93% / 99.1% | 66% / 92.3% |
| 10 | h8 | 115 | 94% / 99.0% | 74% / 88.3% |
| 6 | h4 | 43 | 98.4% / 93% | 89.8% / 44% |
| 6 | h8 | 83 | 32% / 95% | 0% / 60% |

**Yes: 33 parameters, 132 bytes, win 97.5% of 8×8 games**, better than the 168-parameter linear model with all 55 inputs. The inputs that mattered on the small board are the ones that matter on the bigger one (the scramble test agrees). What doesn't carry over is reliability: 4 of the 12 runs fell into the same ~30% self-trap, so on 8×8 you'd want more seeds. The 2-neuron network that won on 6×6 didn't find a winning solution on 8×8 in either run. The 6-input models mostly fail by *starving*, the same weakness as the 6×6 linear model on those inputs.

The 8×8 winners are cautious, though: the 33-parameter model needs 26.6 steps per food, against 16.0 for the Hamiltonian cycle. It wins by following its tail, not by racing.

![The 33-parameter model on 8×8](../figures/F2_gameplay_n8.gif)

*The 33-parameter linear model (left), greedy (middle) and the Hamiltonian cycle (right) on the same 8×8 game, every 6th step shown.*

Turning it into rules teaches the same lesson as on 6×6, more sharply. A 6-rule tree agrees with it on 99% of moves and wins only 61% of games. A 32-rule tree (agreeing on more than 99.9% of moves) plays at 98.6% fill and wins 95.0%, against the network's 97.5%.

### 8. Is there a size threshold?

The map's columns jump from 2 to 4 to 8 neurons. To look for a sharp "now it can do it" point, I took the 6 inputs from the 6×6 ladder and trained every size from 1 to 24 hidden neurons, plus the linear model, three seeds each.

![Fine-grained model sizes on the 6 inputs](../figures/F10_jump_n6.svg)

*One dot per seed. Grey: trapped itself early. Yellow: survives a long time but wins far less. Blue: wins at least 85% of games.*

There's no sharp threshold. One hidden neuron (13 parameters) never gets past 38% fill. The linear model (21 parameters) is the most *reliable* small model: all three seeds fill 92 to 93% and win about 60%, losing almost entirely to starvation. From 4 hidden neurons up, the best seed reaches about 90% wins (43 parameters: 89%; 63: 96%; 83: 99%), and more neurons don't raise that ceiling.

What more neurons *do* buy is reliability. Every size up to 16 neurons has at least one seed stuck in the early self-trap or in the "survives but rarely finishes" mode; only at 24 neurons (243 parameters) do all three seeds win more than 90%. On this evidence, bigger networks aren't more *capable* at this task, they're easier to *train*.

### 9. Evolution or reinforcement learning?

Everything above was trained with evolution strategies. Is that a handicap? I gave ES and PPO the same budget, 2 GPU-minutes of compute per run, on two 6×6 cells: the classic inputs with 8 hidden neurons, and the ladder's 6 inputs with 16 hidden neurons. Two seeds each.

![ES vs PPO with the same budget](../figures/F11_es_vs_ppo.svg)

*One dot per seed. Same network sizes, same inputs, same compute.*

| inputs, model | method | fill | wins |
|---|---|---|---|
| classic 6, h8 (83 params) | evolution strategies | 64% / 57% | 0% / 0% |
| | PPO | 52% / 50% | 0.6% / 0.2% |
| ladder's 6, h16 (163 params) | evolution strategies | **99.8% / 99.4%** | **97.8% / 94.9%** |
| | PPO | 92.5% / 92.1% | 37% / 33% |

With this budget, ES wins clearly. Both methods learn to survive (PPO's models fill 92% of the board), but only ES learns to *finish* games. One honest caveat: I didn't tune PPO's settings for this problem, while ES had a whole night of use. Tiny networks do suit ES, though. With 100 to 200 parameters, trying hundreds of jittered copies at once is cheap, and the batched arena runs them all in parallel. PPO's strength, learning from every step's reward, matters more when there are far more parameters to fit.


### 10. Versus humans

I didn't run my own human study. One already exists on exactly this board size: in a 2026 paper, Joseph O'Hagan had 18 people play Snake on 5×5, 6×6 and 7×7 boards, five games per board, in two modes ([O'Hagan, *Player Experience and the Mathematics of Snake*, IEEE GEM 2026](https://eprints.gla.ac.uk/395865/), doi:[10.1109/GEM72276.2026.11747032](https://doi.org/10.1109/GEM72276.2026.11747032)). In the *automatic* mode the snake moves on its own at a fixed speed, as in the classic phone game. In the *turn-based* mode it waits for each key press, so you can think as long as you like. That second mode is the fair comparison, because my models never face a clock either.

The paper scores each game as the snake's length as a share of the maximum, which is the same thing as my "fill".

| 6×6 | mean fill | games won (board filled) |
|---|---|---|
| people, real-time (O'Hagan 2026, 90 games) | 23.7% | 0% |
| greedy baseline | 43% | 0% |
| 323-param network on the classic 6 inputs | 65% | 0% |
| people, turn-based, no time pressure (O'Hagan 2026, 90 games) | 75.7% | 47.8% |
| **31-param network (10 inputs)** | **99.7%** | **98.0%** |
| Hamiltonian cycle | 100% | 100% |

*People's numbers are from the paper's Table III. They are not from the same game code or the same 1,000 test games, so read this as context, not as a matched comparison.*

Under time pressure, people do worse than every learned model here, and even worse than greedy. Given unlimited time to think, they fill three quarters of the board and win about half their games: better than any model on the classic inputs, but well short of the 31-parameter network. The paper's explanation fits this post's: 6×6 is the "easiest" board mathematically, because it has a Hamiltonian cycle, but the players mostly didn't notice that structure. The tiny network doesn't "notice" it either. Its tail-reachability inputs just keep it from ever cutting itself off.

The differences, so you don't over-read the table: different implementations (I don't know their starting length or how they placed food), novice players with one practice round, and 90 games per mode against 1,000. If you want to put yourself in the table, the [play page](index.html) has a study mode with the exact test games the models played.

## What I learned

1. **Snake needs very little brain, if it gets the right question answered.** 31 to 33 parameters (124 to 132 bytes) win 98 to 99.5% of 6×6 games, and the same 33-parameter model with the same 10 inputs wins 97.5% on 8×8.
2. **Which inputs matter: food direction and "can I still reach my tail?".** Three independent tests (scramble, remove-and-retrain, the elimination ladder) and two board sizes agree. An exhaustive search over every combination of 3 yes/no inputs found the same answer.
3. **The flood fill is a shortcut, not a requirement.** Without any search, a 150-parameter linear model learns to win 96 to 98% of 6×6 games from the cells around its head, but it needs about eight times more training. A 16-neuron version even rediscovered a Hamiltonian-style fixed route on its own.
4. **Some inputs really are not enough.** The six "classic" yes/no inputs stay at 59 to 65% fill however big the network and however long it trains.
5. **Size buys reliability, not capability.** Above a handful of neurons, the best seed barely improves with size; what improves is how many seeds succeed.
6. **"Can't" often meant "not trained enough yet".** The no-flood-fill result flipped when I gave it more time, and the ladder's 1- and 2-input failures were a bad starting point, not a lack of information. Checking against exhaustive search and longer runs saved me from two wrong conclusions.
7. **A network that agrees with you 99% of the time can still play much worse.** The rare moves that decide a game are exactly the ones a small rule set misses.

## What I'd be careful about

- **Budgets, not limits.** Every model trained for a fixed budget of generations and GPU minutes on one laptop. "Model X reached 70%" means "within this budget". This bit me once already: the no-flood-fill models looked capped at 50 to 94% fill until a run with eight times the budget took all of them past 99%. Any "can't" in this post is a "didn't, within the budget".
- **Few seeds.** Most cells have 2 or 3 seeds. The decoy control showed that two seeds of the *same* setup can differ by 0.17 in fill, so I only trust differences larger than that, or ones confirmed by a second method.
- **Evolution strategies have blind spots.** With a handful of yes/no inputs the search landscape is flat, and starting from a previous model can leave ES stuck on a plateau (the ladder's 1- and 2-input steps). Where that mattered I checked against an exhaustive search instead of trusting the trained model.
- **The inputs are hand-made.** "55 inputs" is my menu, not the space of all possible inputs, and the flood-fill inputs hand the network a piece of planning. Results about "how small" always come with "given which inputs".
- **Humans from someone else's study.** The human numbers come from a published 18-person study with its own game code and its own games, not from the 1,000 test games the models played. They give the scale of human play, not a matched comparison.

