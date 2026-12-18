"""Teacher -> student imitation (DAgger).

The teacher is a big trained model (h64 on all 55 inputs). The student is a
small model, possibly with very few inputs. Each round:
  1. play games where the *student* drives (with probability beta the teacher
     drives instead; beta decays to 0), so we collect the states the student
     actually visits, including its mistakes;
  2. label every visited state with the teacher's action;
  3. add to the dataset and retrain the student with cross-entropy.
If a student that failed when trained alone succeeds here, the limit was
learning (finding the weights), not capacity (whether good weights exist).
"""
from __future__ import annotations

import time

import torch

from .safety import pace
import torch.nn as nn

from .env_batched import BatchedSnake
from .evaluate import train_seeds_tensor
from .features import compute_features
from .models import hidden_of
from .ppo import Policy
from .safety import get_guard


def dagger(n, teacher, features, arch, device="cuda", rounds=8, games=512, epochs=6, max_samples=600_000,
           seed=0, log=print, max_steps=None):
    guard = get_guard()
    torch.manual_seed(seed)
    teacher = teacher.to(device)
    stu = Policy(len(features), hidden_of(arch)).to(device)
    opt = torch.optim.Adam(stu.parameters(), lr=3e-3)
    X, Y = [], []
    max_steps = max_steps or 6 * n ** 3
    hist = []
    for rnd in range(rounds):
        guard.tick()
        t0 = time.time()
        beta = max(0.0, 1.0 - rnd / 3)  # teacher drives sometimes in the first rounds
        env = BatchedSnake(n, train_seeds_tensor(4242 + seed * 31, rnd * games, games, device), device=device)
        gen = torch.Generator(device=device).manual_seed(seed * 1000 + rnd)
        with torch.no_grad():
            for t in range(max_steps):
                alive = ~env.done
                xs = compute_features(env, features)
                xt = compute_features(env, teacher.features)
                ta = teacher.logits(xt).argmax(1)
                sa = stu(xs).argmax(1)
                X.append(xs[alive]); Y.append(ta[alive])
                use_t = torch.rand(games, device=device, generator=gen) < beta
                env.step(torch.where(use_t, ta, sa))
                if t % 16 == 15:
                    pace()
                if t % 16 == 0 and bool(env.done.all()):
                    break
        Xa, Ya = torch.cat(X), torch.cat(Y)
        if len(Xa) > max_samples:
            keep = torch.randperm(len(Xa), device=device)[-max_samples:]
            Xa, Ya = Xa[keep], Ya[keep]
        X, Y = [Xa], [Ya]
        bs = 4096
        for _ in range(epochs):
            perm = torch.randperm(len(Xa), device=device)
            for i in range(0, len(Xa), bs):
                idx = perm[i:i + bs]
                loss = nn.functional.cross_entropy(stu(Xa[idx]), Ya[idx])
                opt.zero_grad()
                loss.backward()
                opt.step()
        with torch.no_grad():
            acc = (stu(Xa[:50000]).argmax(1) == Ya[:50000]).float().mean().item()
        fill = (env.length.float() / n ** 2).mean().item()
        hist.append({"round": rnd, "samples": len(Xa), "agree": acc, "rollout_fill": fill})
        log(f"  DAgger round {rnd}: {len(Xa)} samples, agrees with teacher {acc:.3f}, rollout fill {fill:.3f} "
            f"({time.time() - t0:.0f}s, {guard.status()})")
        guard.after_iteration()
    return stu, hist
