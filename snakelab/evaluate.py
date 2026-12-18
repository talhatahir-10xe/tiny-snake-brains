"""Fixed-seed evaluation protocol and rollout helpers.

Evaluation seeds are odd numbers, training seeds are even numbers, so the two
can never overlap. Every model is scored on the same 1,000 evaluation games per
board size.
"""
from __future__ import annotations

import torch

from .safety import pace

from .env_batched import BatchedSnake
from .env_reference import DEATH_WALL, DEATH_SELF, DEATH_STARVE
from .features import compute_features
from .rng import episode_seed

EVAL_BASE = 0xE7A1


def eval_seeds(n, count=1000):
    return [episode_seed(EVAL_BASE + n, i) | 1 for i in range(count)]


def train_seeds(base, start, count):
    return [episode_seed(base, start + i) & 0xFFFFFFFE for i in range(count)]


def train_seeds_tensor(base, start, count, device):
    from .rng import hash32_torch
    i = torch.arange(start, start + count, device=device, dtype=torch.int64)
    return hash32_torch(torch.full_like(i, (base ^ 0x5EED5EED) & 0xFFFFFFFF), i) & 0xFFFFFFFE


def max_steps_for(n):
    """Upper bound on a game's length: every food can take at most 2*N*N steps."""
    return 2 * n * n * n * n + 10


def rollout(env, act_fn, max_steps=None, check_every=16):
    """Run all games in ``env`` until they're all done (or ``max_steps``)."""
    max_steps = max_steps or max_steps_for(env.n)
    t = 0
    while t < max_steps:
        a = act_fn(env)
        env.step(a)
        t += 1
        if t % check_every == 0:
            if bool(env.done.all()):
                break
            pace()
    return env


def metrics(env):
    N = env.n
    L = env.length.float()
    foods = (L - 3).sum().clamp(min=1)
    d = env.death
    return {
        "games": env.B,
        "win_rate": env.won.float().mean().item(),
        "mean_fill": (L / (N * N)).mean().item(),
        "median_length": L.median().item(),
        "mean_length": L.mean().item(),
        "mean_steps": env.steps.float().mean().item(),
        "steps_per_food": (env.steps.float().sum() / foods).item(),
        "death_wall": (d == DEATH_WALL).float().mean().item(),
        "death_self": (d == DEATH_SELF).float().mean().item(),
        "death_starve": (d == DEATH_STARVE).float().mean().item(),
    }


def per_game(env):
    return {"length": env.length.tolist(), "steps": env.steps.tolist(), "won": env.won.tolist(),
            "death": env.death.tolist()}


def make_policy_fn(policy, scramble=None, gen=None, fix=None):
    """Callable env -> actions for a TinyPolicy. ``scramble`` is a list of lists of
    feature names; each inner list is shuffled jointly across the batch each step.
    ``fix`` maps feature name -> constant (an "ablate to constant" test: unlike a
    shuffle, it also removes any randomness an input supplies)."""
    feats = policy.features
    cols = [[feats.index(f) for f in grp if f in feats] for grp in (scramble or [])]
    cols = [c for c in cols if c]
    fixed = [(feats.index(f), v) for f, v in (fix or {}).items() if f in feats]

    def fn(env):
        x = compute_features(env, feats) if feats else torch.zeros(env.B, 0, device=env.grid.device)
        for c in cols:
            perm = torch.randperm(env.B, device=x.device, generator=gen)
            x[:, c] = x[perm][:, c]
        for c, v in fixed:
            x[:, c] = v
        return policy.logits(x).argmax(1)

    return fn


@torch.no_grad()
def evaluate_policy(policy, n, device, count=1000, scramble=None, seed=0, seeds=None, fix=None):
    env = BatchedSnake(n, seeds or eval_seeds(n, count), device=device)
    gen = torch.Generator(device=device).manual_seed(seed) if scramble else None
    rollout(env, make_policy_fn(policy.to(device), scramble, gen, fix))
    return metrics(env), env


@torch.no_grad()
def evaluate_baseline(name, n, device, count=1000):
    from .baselines import make_baseline
    env = BatchedSnake(n, eval_seeds(n, count), device=device)
    pol = make_baseline(name, n, device)
    rollout(env, pol)
    return metrics(env), env
