"""E0a: how fast is the arena? Game-steps per second vs batch size and board size.

Modes:  env      - just the game rules
        cheap    - rules + all non-search features (49 inputs)
        all      - rules + all 55 features, including the flood fill
Runs on the GPU (and CPU for comparison) and respects the thermal guard.
Each setting runs for ~1-2 seconds.
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd
import torch

from snakelab.env_batched import BatchedSnake
from snakelab.feature_spec import FEATURE_NAMES, NAMED_SETS
from snakelab.features import compute_features
from snakelab.safety import get_guard
from snakelab.evaluate import train_seeds


def bench(n, B, mode, device, steps):
    env = BatchedSnake(n, train_seeds(7, 0, B), device=device)
    gen = torch.Generator(device=device).manual_seed(0)
    names = {"cheap": NAMED_SETS["NO_SEARCH"], "all": FEATURE_NAMES}.get(mode)

    def one():
        if names:
            compute_features(env, names)
        a = torch.randint(0, 3, (B,), device=device, generator=gen)
        # Finished games stay in the batch (frozen); the vectorized step costs the same either way.
        env.step(a)

    for _ in range(8):  # warm-up (includes compilation on first use)
        one()
    if device == "cuda":
        torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(steps):
        one()
    if device == "cuda":
        torch.cuda.synchronize()
    dt = time.perf_counter() - t
    return B * steps / dt, dt / steps * 1000


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/arena_benchmark.csv")
    args = ap.parse_args()
    guard = get_guard()
    guard.context = "benchmark"
    from snakelab import accel
    rows = []
    impls = [("gpu-compiled", "cuda", True), ("gpu-eager", "cuda", False), ("cpu-eager", "cpu", False)]
    for impl, device, comp in impls:
        accel.set_enabled(comp)
        for n in [6, 8, 10, 12]:
            if impl == "cpu-eager" and n != 8:
                continue
            for B in [64, 256, 1024, 4096, 16384]:
                if device == "cpu" and B > 4096:
                    continue
                for mode in ["env", "cheap", "all"]:
                    guard.tick()
                    steps = 40 if mode != "all" else 20
                    sps, ms = bench(n, B, mode, device, steps)
                    rows.append({"impl": impl, "device": device, "n": n, "batch": B, "mode": mode,
                                 "game_steps_per_s": sps, "ms_per_step": ms})
                    print(f"{impl:12s} N={n:2d} B={B:5d} {mode:5s} {sps:12,.0f} game-steps/s  {ms:7.2f} ms/step",
                          flush=True)
                    guard.after_iteration()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(args.out, index=False)
    print("saved", args.out)


if __name__ == "__main__":
    main()
