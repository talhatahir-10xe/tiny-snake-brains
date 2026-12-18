"""Hand-written reference players: random, greedy and Hamiltonian cycle."""
from __future__ import annotations

import torch

from .env_reference import DIRS
from .features import compute_features


def hamiltonian_cycle(n: int):
    """Absolute heading to take from each cell (row-major list of length n*n).

    Serpentine over columns 1..n-1, with column 0 as the return path. The
    orientation is chosen so the start row (n//2) runs to the right, matching
    the snake's starting heading, so the snake can follow it from step one.
    """
    assert n % 2 == 0, "Hamiltonian cycle needs an even board"
    order = []
    for r in range(n):
        cols = range(1, n) if r % 2 == 0 else range(n - 1, 0, -1)
        order += [(r, c) for c in cols]
    order += [(r, 0) for r in range(n - 1, -1, -1)]
    if (n // 2) % 2 == 1:  # mirror vertically so row n//2 runs right
        order = [(n - 1 - r, c) for r, c in order]
    succ = [0] * (n * n)
    for i, (r, c) in enumerate(order):
        r2, c2 = order[(i + 1) % len(order)]
        succ[r * n + c] = DIRS.index((r2 - r, c2 - c))
    return succ


def hamiltonian_actions_reference(g):
    succ = hamiltonian_cycle(g.n)
    r, c = g.head
    d = succ[r * g.n + c]
    return (d - g.heading + 1) % 4


class HamiltonianPolicy:
    name = "hamiltonian"

    def __init__(self, n, device):
        self.table = torch.tensor(hamiltonian_cycle(n), device=device)

    def __call__(self, env):
        d = self.table[env.head_r * env.n + env.head_c]
        a = (d - env.heading + 1) % 4
        return a.clamp(0, 2)


class RandomPolicy:
    name = "random"

    def __init__(self, seed=0):
        self.gen = None
        self.seed = seed

    def __call__(self, env):
        if self.gen is None:
            self.gen = torch.Generator(device=env.grid.device).manual_seed(self.seed)
        return torch.randint(0, 3, (env.B,), device=env.grid.device, generator=self.gen)


class GreedyPolicy:
    """Move toward the food unless that move is deadly; prefer going straight."""
    name = "greedy"
    names = ["danger_F", "danger_L", "danger_R", "food_is_F", "food_is_L", "food_is_R"]

    def __call__(self, env):
        f = compute_features(env, self.names)
        danger, food = f[:, :3], f[:, 3:]
        # Columns are F, L, R; actions are L=0, F=1, R=2.
        score = (1 - danger) * 10 + food * 2 + torch.tensor([0.5, 0.0, 0.0], device=f.device)
        # score columns F, L, R -> actions 1, 0, 2
        return torch.stack([score[:, 1], score[:, 0], score[:, 2]], 1).argmax(1)


def make_baseline(name, n, device):
    if name == "hamiltonian":
        return HamiltonianPolicy(n, device)
    if name == "random":
        return RandomPolicy()
    if name == "greedy":
        return GreedyPolicy()
    raise ValueError(name)
