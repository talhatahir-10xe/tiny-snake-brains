# Analysis notes (written while the queue runs)

Running notes for the blog, written as each job finished. Every number here comes from
`results/` (runs.csv, jobs/*.json, importance_*.csv). Newest at the bottom.

## 06:15–07:02 CORE6 (6×6, 43 runs in one ES job, 168 generations, 15 busy-min)

- **Thermals changed the plan.** The GPU heats from ~64 °C to ~80 °C in about 5 s at full load. Pausing only
  between generations (each takes several seconds) overshot. One hard stop at 82 °C (06:43, no work lost:
  checkpoint every 4 min plus at the stop), and 53% of the time was spent paused. Fix: a temperature-aware
  pacer inside the game loop (`Guard.pace`, `configs/safety.yaml: pacing`). It reads the GPU temperature every
  0.5 s and lowers the duty cycle as the temperature rises. Afterwards the GPU held 66–72 °C with zero hot pauses,
  and 10 generations took 2.3 min instead of ~3.
- **Lesson:** never run my own CPU-heavy checks next to training. A 2-thread CPU eval pushed the CPU to 96 °C
  (shared heat pipes); it dropped to 53 °C as soon as I stopped it.
- **With all 55 inputs, 6×6 is easy, even for a linear model.** Per size, all inputs (eval: 1000 games):

  | model | params | best fill | median fill (3 seeds) | seeds ≥ 90% fill | best win |
  |---|---|---|---|---|---|
  | h2 | 121 | 0.951 | 0.795 | 1/3 | 0.510 |
  | linear | 168 | 0.995 | 0.988 | 3/3 | 0.981 |
  | h4 | 239 | 0.919 | 0.892 | 1/3 | 0.504 |
  | h8 | 475 | 0.991 | 0.980 | 2/3 | 0.970 |
  | h16 | 947 | 0.970 | 0.946 | 2/3 | 0.869 |
  | h32 | 1,891 | 0.988 | 0.978 | 3/3 | 0.927 |
  | h64 | 3,779 | 0.994 | 0.992 | 3/3 | 0.973 |

  So model size is not the bottleneck when the inputs include flood fills. The inputs are doing the thinking.
  That makes the restricted sets (NO_SEARCH, CLASSIC, the elimination ladder) the real test.
- **Seed failures are optimisation traps, not capacity.** h2 s2, h8 s1 and h16 s0 plateau at ~0.5 fill
  (dying by self-collision ~95%), while other seeds of the *same* size win. Report "share of seeds reaching a
  level", not just the best seed.
- **Note:** h2 (121 params) is smaller than linear (168) with 55 inputs. The "ladder" isn't monotonic in
  parameters, so the frontier uses parameter counts, not ladder position.
- **Remove-and-retrain (h32, 2 seeds per group): only food and tail are clearly needed.** Without food: 0.29
  fill. Without tail: 0.83–0.86 fill, ~0 wins. The "without decoy" control gave 0.987 and 0.813. Removing
  inputs that carry *nothing* still moved one seed by 0.17, so with 2 seeds anything below about ±0.15 is noise.
  Without the 5×5 view, both seeds did *better* (0.994/0.995): fewer inputs, easier search.
- **Gating (learned on/off switch per input) is weak with ES.** λ=1.0 kept 17–18 inputs at 0.94–0.96 fill, but
  one of those models kept all 3 decoys. The penalty's gradient is small next to the noise from game outcomes,
  so the gates drift instead of converging to zero. In one model a decoy had the 4th-largest first-layer weight.
- **Checked: the models do not use decoys as a randomness source.** Hypothesis: a memoryless deterministic policy can
  loop, and noise breaks ties. Test: fix each decoy to its mean (fix-to-constant, which a shuffle can't do). The
  change was at most 0.01 fill, so the hypothesis is rejected. Large weights on decoys cancel out downstream.
  **Weight size is a misleading importance measure; behavioural tests aren't.**
  (`scripts/decoy_check.py` reproduces this. It was stopped mid-run to protect the CPU and will be rerun when idle.)

## 07:04–07:11 SCRAMBLE6 (3 × h64, 2 reps, 500 games)

- **Sanity check passes:** decoys rank 49, 51 and 54 of 55. The decoy group is last (−0.005 ± 0.009 = noise).
- Group ranking (drop in score when scrambled): tail 1.69, food 1.52, view 1.25, danger 1.08, self 0.25,
  rays 0.19, space 0.12, decoy −0.005.
- Top single inputs: tail reachable ahead (1.23), food is ahead (1.16), tail reachable left (1.13), cell 1 ahead
  blocked (0.72), tail reachable right (0.68).
- The key *search* input is **tail reachability**, not free space. Free space (also a flood fill) matters little.
- `food_is_F` has a huge spread across seeds (1.16 ± 0.87): models lean on different copies of redundant
  information. That's why per-input scores need several models.

## 07:12–07:37 LADDER6 (greedy backward elimination, h32 warm-started, 2 seeds per step)

| inputs kept | fill | win | kept |
|---|---|---|---|
| 24 | 0.997 | 0.988 | |
| 16 | 0.996 | 0.979 | |
| 10 | 0.997 | 0.985 | |
| 6 | 0.993 | 0.935 | danger right, food ahead, tail reachable ahead/left/right, hunger |
| 4 | 0.873 | 0.527 | food ahead, tail reachable ahead/left/right |
| 3 | 0.873 | 0.527 | food ahead, tail reachable ahead/right |
| 2 | 0.098 | 0 | food ahead, tail reachable right |
| 1 | 0.098 | 0 | food ahead |

- **6 inputs are enough for 93.5% wins on 6×6.** Three of them are flood fills ("can I still reach my tail if I go
  ahead / left / right?"). Tail reachability also encodes danger: walking into a wall makes the tail unreachable.
- k=4 and k=3 have *identical* results: the k=4 model already ignored "tail reachable left".
- **ES breaks on tiny binary input sets.** With 2–3 binary inputs the network is a lookup table over 4–8
  situations, so jittering the weights almost never changes a decision. The fitness landscape is flat: k=3
  stalled from generation 40 with both seeds identical, and k=2/k=1 never moved from 0.097.

## 07:40 EXHAUST6 (every lookup-table policy for tiny binary input sets, 32 train games, best 8 re-scored on 1000 eval games)

| inputs | policies | best possible fill | best possible win | ES got |
|---|---|---|---|---|
| ladder 3: food ahead, tail reachable ahead/right | 6,561 | 0.873 | 0.527 | **0.873 / 0.527 (the optimum)** |
| ladder 2: food ahead, tail reachable right | 81 | 0.348 | 0 | 0.098 (stuck) |
| ladder 1: food ahead | 9 | 0.220 | 0 | 0.098 (stuck) |
| danger only (3) | 6,561 | 0.117 | 0 | |
| food only (3) | 6,561 | 0.292 | 0 | |
| tail reachable only (3) | 6,561 | 0.117 | 0 | |

- ES found the exact optimum for the 3-input set. For 2 and 1 inputs, the information supports much more than ES
  found. This separates "missing information" from "optimiser stuck".
- The optimal 3-input player, as 8 rules: go straight if the tail stays reachable that way and (the food is ahead or
  turning right would cut off the tail); turn right if the tail stays reachable that way; otherwise turn left.
  A right-hand tail-follower that cuts straight for food.
- Each yes/no family alone is useless (danger only 0.117, tail only 0.117: they never eat; food only 0.292: it eats,
  then traps itself). Combining food direction with tail reachability is what works.
- Next: EXHAUST6_ALL plays every 2- and 3-subset of the 9 binary non-view inputs × every table (84 triples × 6,561),
  to find the best possible 3-yes/no-input player overall.

## 07:40–07:46 MAP6, cheap job (NO_SEARCH 49 inputs, CLASSIC 6, ladder1; 7 sizes × 2 seeds; pop 64, 300 gens = 4.6 busy-min)

- **Without the flood fills, a network can learn to plan, but it needs size and luck.** Best NO_SEARCH: h64 s1
  (3,395 params): fill 0.940, win 0.783, self-collision deaths only 19.8%. Other NO_SEARCH models land at 0.50–0.87
  fill, mostly 0 wins. With flood fills, a 168-param linear model won 98%.
- **CLASSIC (danger ×3 + food direction ×3, the usual tutorial inputs) plateaus at 0.54–0.65 fill and 0 wins at
  every size** (21 to 643 params). That's an information limit: size doesn't help. It still beats greedy (0.433).
- **ladder1 (food ahead only) trained from scratch: every model reached 0.220, the exhaustive optimum.** The ladder's
  warm-started k=1/k=2 runs stayed at 0.098, so the warm start trapped ES on a flat plateau; ES from a random start
  found the optimum.
- NO_SEARCH was still improving at the 300-generation cap, so I added NOSEARCH6: 5 sizes × 3 seeds, pop 128, up to
  1,200 gens / 20 busy-min.

## Thermal effect of the in-iteration pacer (thermal_log.csv, 5 s polls during jobs)

| period | paused (hot) share of work time | GPU mean / p95 / max | CPU mean / p95 / max |
|---|---|---|---|
| 06:15–06:55, pause-between-iterations only | 52% | 68.7 / 78 / 82 °C (1 hard stop) | 64.8 / 77 / 93 °C |
| 06:55–07:48, with the GPU pacer (+ CPU pacer from MAP6) | 18% | 59.6 / 69 / 72 °C | 71.8 / 88 / 96 °C* |

\\* the CPU peak is my own CPU-side check running next to training (07:04); stopped.

## 07:59–08:55 MAP6, flood-fill job (ladder sets 16/10/6/4/3/2 × 7 sizes × 2 seeds, pop 64, 214 gens = 24 busy-min)

**Headline: 33 parameters (132 bytes) win 99.5% of 6×6 test games.** `ladder10_linear_s1`: linear, 10 inputs
(danger right, food ahead, tail reachable ahead/left/right, hunger, 4 view cells around the head), fill 0.9993,
win 0.995, 19.0 steps per food (slower than the Hamiltonian cycle's 9.0: a cautious tail-follower). Its other
seed: 0.994 / 0.928.

| set | smallest cell reaching 90% wins | other notes |
|---|---|---|
| ladder16 | linear, 51 params: 0.991 (other seed 0.000!) | |
| ladder10 | **linear, 33 params: 0.995 / 0.928** | |
| ladder6 | h4, 43 params: 0.94 (other seed 0.00); h8 83 params: 0.984 / 0.938 | linear (21 params): 0.58–0.64 win, starves 36–40% |
| ladder4 | none; best 0.90 fill, 0.56 win | above the 3-input optimum (0.873/0.527) |
| ladder3 | none; many runs at exactly 0.873/0.527 | = the exhaustive optimum |
| ladder2 | none; best 0.35 fill | = the exhaustive optimum (0.348), found from a random start |

- From a random start, ES reaches the exhaustive optimum for 2 and 3 inputs. The ladder's warm start is what got
  stuck, not ES itself.
- **Bimodal seeds:** many cells have one seed at ~1.0 and the other at 0.38–0.44 fill (e.g. ladder16 linear,
  ladder6 h4/h16). The 0.4 trap (die by self-collision mid-game) is a common attractor. Report best and both seeds.
- The linear 21-param model on 6 inputs fails by **starving** (36–40%), not crashing: without a hidden layer it can
  loop safely but not break the loop for food. One hidden layer of 8 fixes it (starve 1.5%).

## 08:57–09:08 EXHAUST6_ALL (every 2- and 3-subset of the 9 binary non-view inputs × every lookup table)

- 36 pairs × 81 tables (42 s) and **84 triples × 6,561 tables = 551,124 players** (590 s), 32 selection games each,
  global top 20 re-scored on the 1,000 eval games.
- **The ladder's greedy picks were globally optimal.** Best triple anywhere: food ahead + tail reachable ahead/right,
  0.873 / 0.527 (= ladder k=3 = the trained network). Its mirror (tail reachable left) is 2nd: 0.868 / 0.513. Best pair:
  food ahead + tail reachable right, 0.348 (= ladder k=2's optimum).
- Best triple **without** any tail-reachability input: danger ahead/left + food ahead, ~0.49 fill (selection games).
  One flood-fill question raises what 3 yes/no inputs can do from ~50% to 87% fill.
- E8_6 (first run) picked `ladder10_mlp_h2_s1`: **31 params (124 bytes), 10 inputs, win 0.98**. An 8-leaf tree agreed
  with it on 99.1% of moves but played at 0.781 fill / 0.496 wins. The 0.9% of disagreements are the decisive moves.
  E8 now grows the tree until it plays within 0.03 of the network (rerun queued as E8_6_b).

## 09:15 thermal gap found and fixed
- 08:53–08:55: the final evaluation of the 84-run map job (84k games with flood fills, one long rollout, no
  iteration boundaries) ran the GPU at 79–82 C for ~70 s. The pacer was active but capped naps at 1 s,
  so duty stayed ~35%; the pause/stop logic only runs in tick() between iterations.
- 08:57: E8 touched raw CPU 97 C for ~10 s (torch CPU ops on all cores + figure/GIF loops with no pacing).
- Fix: pace() now *holds* the loop at GPU >= 75 C or raw CPU >= 92 C until 6/12 C cooler (max 3 min); nap cap
  4 s; torch CPU threads capped at 2 in every queue step; E8 tree/GIF loops call pace(). Tested with fake sensors.
- Since the 08:00 pacer loosening, during training: GPU mean 65 C, 95th pct 72 C, no hot pauses.

## 09:09–09:49 NOSEARCH6 (49 inputs, no flood fills; pop 128, 1,200 gens, 18 busy-min; 5 sizes × 3 seeds)

**This overturns the map's "no flood fills" row: it was under-trained.** With 8× the samples (1,200 gens × pop 128
vs 300 × 64), all 15 runs fill >= 99.1% and win 95.8–99.8% of test games:

| model | params | fill (3 seeds) | wins (3 seeds) | steps/food |
|---|---|---|---|---|
| linear | 150 | .995/.997/.996 | .977/.964/.962 | 9.4 |
| h8 | 427 | .995/1.00/.993 | .993/.997/.973 | 8.1–10.6 |
| h16 | 851 | .999/.997/1.00 | .998/.990/.998 | 8.2–17.9 |
| h32 | 1,699 | .998/.997/.998 | .985/.997/.988 | 8.1–10.6 |
| h64 | 3,395 | .991/.995/.998 | .958/.978/.998 | 8.0–8.4 |

- The flood fill is **not** necessary. What it buys: much smaller networks (31–33 params vs 150 for the smallest
  no-search winner tried) and much less training (search sets won within 214 gens at pop 64).
- No-search winners are *faster*: 8–9.5 steps per food (Hamiltonian cycle 9.0; flood-fill tiny models 16–19).
  Several beat the cycle's speed while winning 99%+.
- Remaining deaths: self-collision 0–3%; starvation ~0.
- Re-plan: CLASSIC6 (same long budget, classic 6 inputs) queued next, to test "classic hits a wall" the same way.
  Want: which inputs replace the flood fill (scramble on the long no-search models).

## 09:51 E8_6_b (tree grown until it plays like the network)
- 31-param net (ladder10_mlp_h2_s1). Trees by leaves, on 300 selection games: 8 leaves agree 99.1% but win 48%;
  16 leaves 99.8% / 91%; **20 leaves agree 99.8%, eval (1,000 games) fill 0.990, win 0.966** (net 0.980). 59 lines.
- First split: tail not reachable ahead -> right if tail reachable right else left. Rest: hunger gates food-seeking;
  hungry + food not ahead -> turn right if clear (circle until food is ahead).

## 09:51–10:06 CLASSIC6 (classic 6 inputs, same long budget: pop 128, 1,200 gens)
- All 15 runs: fill 0.587–0.648, wins <= 0.2%, 91–99% of deaths are self-collisions. Same as the short map run
  (0.54–0.65). **For classic inputs the wall is information, not training.**
- 7 of 15 runs (linear, h8, h16, h32, h64) end on identical numbers (fill 0.642, 7.605 steps/food): with 6 yes/no
  inputs there are only 64 situations, so different networks converge to the same lookup table.
- Contrast: no-search (49 inputs, includes 5x5 view + tail direction + hunger) wins 96–99.8% with the same budget.
  What classic lacks is any view of the body's shape beyond the 3 adjacent cells.

## 10:08 SCRAMBLE6_NS (no-search long models: linear s0, h16 s2; 2 reps × 500 games)
- Groups: danger 1.85, view 1.84, rays 1.38, food 1.24, self 0.66, tail 0.60, decoy 0.004. Decoys rank 44, 46, 49 / 49.
- Single inputs: cell ahead 1.82, danger F/L/R 1.70–1.77; then view cells beside/behind the head. Scrambling ONE local
  input nearly destroys these models (drop ~1.8 of 2). Linear also uses hunger (1.11), body distance ahead, tail_fwd.
- Route consistency (scripts/route_consistency.py, 200 games, share of visits leaving a cell in its most common
  direction; Hamiltonian cycle = 1.0): no-search h16 0.89 overall, **0.998 once the snake is half the board** — it
  has learned a fixed cycle for the endgame. No-search linear 0.66/0.67 (adaptive). Flood-fill models 0.80–0.85.
## 10:09 thermal incident (mine): route_consistency.py (1 thread, nice 19) beside CORE8's startup compile -> CPU
  96.5 C for ~15 s (guard paused CORE8; nothing lost). New rule: analysis only via scripts/cool_run.py.

## 10:08–11:45 CORE8 (8×8, all 55 inputs, 7 sizes × 2 seeds + E2 side runs; budget raised to 45 busy-min, 153 gens)
| model | params | fill (s0/s1) | wins (s0/s1) |
|---|---|---|---|
| h2 | 121 | .407/.751 | 0/0 |
| **linear** | 168 | .901/**.988** | .075/**.937** |
| h4 | 239 | .938/.420 | .662/0 |
| h8 | 475 | .663/.876 | .017/.474 |
| h16 | 947 | .947/.394 | .754/0 |
| h32 | 1,891 | .950/.907 | .838/.429 |
| h64 | 3,779 | .982/.754 | .888/.122 |
- Best: gated-0.3 h32 0.998 / 0.980; minus-view h32 0.996 / 0.968. Linear 168 params wins 93.7% on 8×8 (one seed).
- Seeds even more bimodal than 6×6 (traps at ~0.4 fill). Curves were still rising (val mean 0.80 at the end) => under-trained.
- Remove-and-retrain (1 seed each, h32): food 0.169 (starves 91%), tail 0.663 / 0 wins, self 0.851 / 2%, space .878/31%,
  danger .887/33%, rays .935/48%, decoy (control) .984/93%, **view .996/97% (better without, as on 6×6)**.
- Steps/food 15–35 (Hamiltonian 16.0, greedy 6.6). Winners are about as fast as the cycle (17.8 for linear).
- Thermal: GPU max 76, CPU max 78 during the job after the restart.

## 11:47–11:57 SCRAMBLE8 (ALL h64 s0 [score 1.87] and s1 [score 0.87, weak], 2 reps × 500 games)
- Top inputs: food_is_F 1.24, tail_reach_F 1.01, tail_reach_L 0.97, tail_reach_R 0.88; then a big gap (danger_F 0.20).
  **Exactly the 6×6 ladder's 4-input set.** Groups: food 1.24, tail 1.20, view 0.96, danger 0.45, rays 0.31, space 0.12,
  self 0, decoy -0.02.
- Decoys rank 39, 40, 45 / 55 (not bottom): the weak s1 model adds noise; group-level decoy drop is ~0.

## 11:59–12:56 TRANSFER8 (6×6 ladder's 10- and 6-input sets trained from scratch on 8×8; 30 busy-min, 150 gens)
| set | model | params | fill (s0/s1) | wins (s0/s1) |
|---|---|---|---|---|
| ladder10 | h2 | 31 | .322/.282 | 0/0 |
| ladder10 | **linear** | **33** | .325/**.995** | 0/**.975** |
| ladder10 | h4 | 59 | .929/.991 | .660/.923 |
| ladder10 | h8 | 115 | .942/.990 | .735/.883 |
| ladder6 | h4 | 43 | .984/.934 | .898/.441 |
| ladder6 | h8 | 83 | .321/.953 | 0/.599 |
- **33 params (132 bytes) win 97.5% of 8×8 games** with the 6×6-derived inputs: the recipe transfers, and beats the
  168-param all-input linear (93.7%). Bimodal seeds again (traps at ~0.32 fill).
- 6-input set: wins up to 89.8% (h4, 43 params); main failure is starvation (10–56%), as with the 6×6 linear-on-6.
- Winners are slow: 26.6 steps/food for the 33-param winner (Hamiltonian 16.0). Cautious tail-following.

## 13:00 E8_8 (33-param linear, ladder10from6, 8×8)
- 6-leaf tree agrees 99% -> wins 61% (selection games); 32-leaf tree agrees 99.98% -> eval fill 0.986, wins 0.950
  (network 0.975). GIFs now always draw the final position (bug: the last frame was skipped) and sample every 6th
  step on 8×8 so the win is visible.

## 13:02–13:31 JUMP6 (6×6, the ladder's 6 inputs, hidden sizes 1..24 + linear, 3 seeds, 15 busy-min)
| model | params | fill (3 seeds) | wins (3 seeds) |
|---|---|---|---|
| h1 | 13 | .29/.22/.38 | 0/0/0 |
| linear | 21 | .93/.93/.92 | .62/.60/.59 (starves ~36%) |
| h2 | 23 | .38/.29/.67 | 0/0/.10 |
| h3 | 33 | .95/.29/.44 | .65/0/0 |
| h4 | 43 | .44/.95/.99 | 0/.67/.89 |
| h5 | 53 | .94/.94/.44 | .63/.62/0 |
| h6 | 63 | .99/.93/.99 | .96/.60/.92 |
| h8 | 83 | .44/.47/1.00 | 0/0/.99 |
| h12 | 123 | .44/.93/.95 | 0/.60/.66 |
| h16 | 163 | 1.00/.94/.95 | .98/.64/.67 |
| h24 | 243 | .99/1.00/1.00 | .94/.97/.98 |
- No sharp capability jump: best seed reaches ~90%+ wins from h4–h6 (43–63 params) on, and doesn't improve much after.
- Reliability grows with size: only h24 has all 3 seeds >= 94% wins; every smaller size has a seed in the ~0.3–0.45
  self-trap or the ~0.93-fill / 60%-win "safe loop, starves" mode. Bigger = easier to train, not more capable.
- Two failure modes are distinct: self-trap (~0.4 fill, dies by collision) vs safe loop (~0.93 fill, starves).

## 13:32–14:02 E7 (ES vs PPO, 2 busy-min per run, 6×6, 2 seeds)
- classic h8: ES fill .641/.567, PPO .520/.497; wins ~0 for both.
- ladder6 h16: ES .998/.994 fill, .978/.949 wins; PPO .925/.921 fill, .372/.333 wins.
- ES clearly better at equal compute for tiny nets here; PPO untuned (caveat in the blog).
## 14:03 queue complete (8 h budget respected). Dropped: E9, MAP8, CORE10, SCRAMBLE10, JUMP8.

## Human baseline (E5): external study instead of a local one
- The user didn't want to play. I did not synthesise human data; I cite O'Hagan 2026 (IEEE GEM, doi 10.1109/GEM72276.2026.11747032),
  N=18, 5 games per condition. 6×6: real-time 23.7% of max score, 0% perfect; turn-based 75.7%, 47.8% perfect (Table III).
- Score = length as % of max, equal to our fill. Starting length and food placement unknown, so this is context, not a matched test.
