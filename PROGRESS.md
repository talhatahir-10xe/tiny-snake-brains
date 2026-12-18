# Progress log

Overnight build, started 2026-12-18 ~05:20 PKT. If the laptop was switched off, read this first.

## Status (updated as work happens)
- [x] Repo scaffold, private GitHub repo, 5-minute autosave (`scripts/autosave.sh`)
- [x] Phase 1: rng, reference env, batched env, thermal guard (`snakelab/safety.py`)
- [x] Phase 2: 55 features (batched + reference), parity tests, torch.compile fast path, arena benchmark, baselines
- [x] Phase 3: ES (batched multi-run), PPO, DAgger distillation, evaluation protocol, resumable runner + queue
- [x] Phase 5 (engine): website game/features/policy in JS, Node parity test passes against Python
- [ ] Phase 4: overnight queue running since 06:11 PKT (`results/queue_log.txt`), budget 8 h (until 14:11)
- [ ] Phase 6: figures (`scripts/make_figures.py`, `scripts/e8_inside.py`)
- [ ] Phase 7: blog post, README, title options
- [ ] Phase 8: publish (Talha flips the repo public and enables Pages; command in README)

## How to resume after a restart
```bash
cd ~/Downloads/snake/tiny-snake-brains
python3 scripts/run_queue.py --hours 6     # skips finished work, resumes half-done jobs from checkpoints
nohup scripts/autosave.sh &                # optional: keep auto-committing
```
Everything is idempotent: finished jobs are recorded in `results/jobs/*.json`; in-progress training
state is in `checkpoints/<job>.pt` (saved every 4 minutes and at every break).

## Safety settings in use (configs/safety.yaml)
- GPU: pause at 75 °C, resume below 65 °C, emergency stop at 82 °C.
- CPU (30 s median): pause at 85 °C, resume below 70 °C, emergency stop at 97 °C
  (no CPU emergency stop during the first 90 s of a process, when torch.compile builds kernels).
- 15 min work / 5 min cooling break; ~65% busy throttle; 2 min between experiments.
- The CPU sleeps while waiting for the GPU (blocking sync), and compilation uses 1 thread.

## Decisions made along the way
- torch.compile works on the RTX 2070 (sm_75): 5x more game-steps/s for the cheap inputs.
- The CPU package sensor spikes 50 -> 97 °C within seconds on this laptop; the guard reacts to the
  30 s median, and the CPU limit pauses instead of killing jobs (pausing stops the load just the same).
- Board 12x12 dropped from training (budget); 10x10 gets the reference models only.
- Elimination ladder steps: 55 -> 24 -> 16 -> 10 -> 6 -> 4 -> 3 -> 2 -> 1.
