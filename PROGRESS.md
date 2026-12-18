# Progress log

Overnight build, started 2026-12-18 ~05:20 PKT. If the laptop was switched off, read this first.

## Status (updated as work happens)
- [x] Repo scaffold, private GitHub repo, 5-minute autosave (`scripts/autosave.sh`)
- [x] Phase 1: rng, reference env, batched env, thermal guard (`snakelab/safety.py`)
- [x] Phase 2: 55 features (batched + reference), parity tests, torch.compile fast path, arena benchmark, baselines
- [x] Phase 3: ES (batched multi-run), PPO, DAgger distillation, evaluation protocol, resumable runner + queue
- [x] Phase 5 (engine): website game/features/policy in JS, Node parity test passes against Python
- [ ] Phase 4: overnight queue running since 06:11 PKT (`results/queue_log.txt`), budget 8 h (until 14:11).
      Done (10:25): E0, BENCH, CORE6, SCRAMBLE6, LADDER6, EXHAUST6, MAP6, E8_6(+b), EXHAUST6_ALL, NOSEARCH6,
      CLASSIC6, SCRAMBLE6_NS. Running: CORE8 (budget raised 30 -> 45 busy-min at 10:21; resumed from gen 51).
      Next: SCRAMBLE8, LADDER8, E8_8, JUMP6, E7, E9_6 (MAP8 and later won't fit by 14:11).
      Order: `configs/queue.txt` (re-read before every step, so it can be edited while the queue runs).
      Restart: `nohup python3 scripts/run_queue.py --deadline 1797585078 >> results/logs/queue_stdout.log 2>&1 &`
- [ ] Phase 6: figures (`scripts/make_figures.py`; E8 runs as queue steps `E8_6`, `E8_8`)
- [ ] Phase 7: blog post (`blog/post.md`, results written section by section as data lands), README, titles
- Findings so far, with numbers: `results/analysis_notes.md`
- [ ] Phase 8: publish (Talha flips the repo public and enables Pages; command in README)

## How to resume after a restart
```bash
cd ~/Downloads/snake/tiny-snake-brains
python3 scripts/run_queue.py --deadline <unix time>   # or --hours N; skips finished work, resumes from checkpoints
nohup scripts/autosave.sh &                # optional: keep auto-committing
```
Everything is idempotent: finished jobs are recorded in `results/jobs/*.json`; in-progress training
state is in `checkpoints/<job>.pt` (saved every 4 minutes and at every break).

## Safety settings in use (configs/safety.yaml)
- GPU: pause at 75 °C, resume below 65 °C, emergency stop at 82 °C.
- CPU (30 s median): pause at 85 °C, resume below 70 °C, emergency stop at 97 °C
  (no CPU emergency stop during the first 90 s of a process, when torch.compile builds kernels).
- 15 min work / 5 min cooling break; ~65% busy throttle; 2 min between experiments.
- In-iteration pacer (`Guard.pace`, `pacing:` in the yaml): reads GPU and CPU temperature every 0.5 s inside
  the game loop and lowers the duty cycle as they rise. Added at 06:55 after the GPU went 64 -> 82 °C in
  ~5 s and triggered one hard stop. GPU has held 55-72 °C since, with almost no pauses.
- The CPU sleeps while waiting for the GPU (blocking sync), and compilation uses 1 thread.

## Decisions made along the way
- torch.compile works on the RTX 2070 (sm_75): 5x more game-steps/s for the cheap inputs.
- The CPU package sensor spikes 50 -> 97 °C within seconds on this laptop; the guard reacts to the
  30 s median, and the CPU limit pauses instead of killing jobs (pausing stops the load just the same).
- Board 12x12 dropped from training (budget); 10x10 gets the reference models only.
- Elimination ladder steps: 55 -> 24 -> 16 -> 10 -> 6 -> 4 -> 3 -> 2 -> 1 (8x8: 16, 6, 3, 1).
- 06:45 re-plan from measured speeds: map jobs packed into two GPU jobs per board (cheap / flood-fill inputs,
  population 64), 2 seeds per map cell, 8x8 side experiments 1 seed, E7 PPO comparison on 2 cells.
- 07:38 ES can't move on tiny binary input sets (flat landscape), so added EXHAUST steps: play every
  lookup-table policy (3^(2^k)) for k <= 3 binary inputs. This gives the true optimum.
- Never run CPU-heavy checks next to training (pushed the CPU to 96 °C once).

## For Talha in the morning
1. Human baseline: open the site locally (`cd site && python3 -m http.server 8000`, then http://localhost:8000),
   tick "Study mode", play the 10 games, click "Download my games (CSV)", save it as `results/human_baseline.csv`, then run
   `python3 scripts/make_figures.py` (F9 appears) and `python3 scripts/build_blog.py`.
2. Pick a title (three options are in a comment at the top of `blog/post.md`).
3. Publish (only you do this):
   `gh repo edit talhatahir-10xe/tiny-snake-brains --visibility public --accept-visibility-change-consequences`
   `gh api -X POST repos/talhatahir-10xe/tiny-snake-brains/pages -f "build_type=workflow"`
