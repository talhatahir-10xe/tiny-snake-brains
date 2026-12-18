"""Batched Snake: thousands of games at once, all state in PyTorch tensors.

Body representation: ``grid[b, r, c]`` holds "steps until this cell frees":
0 = empty, 1 = tail tip, ``length`` = head. One step without eating is just
"decrement every positive cell, write ``length`` at the new head". Eating skips
the decrement. This turns the whole body update into two tensor ops, with no
ring buffers or per-game Python loops, and the tail is simply ``grid == 1``.

Collision rule: the new head dies if its cell holds a value >= 2. The tail
(value 1) is about to move, so it counts as free. When eating, the new head is
on the food cell, which is never body, so the "tail stays when eating" rule
needs no special case.

Finished games are frozen (they stop changing). ``reset_where`` restarts a
subset with new seeds, for auto-reset style training (PPO).
"""
from __future__ import annotations

import torch

from .rng import hash32_torch
from .env_reference import DEATH_NONE, DEATH_WALL, DEATH_SELF, DEATH_STARVE, REWARD_EAT, REWARD_DIE, REWARD_WIN

DR = [-1, 0, 1, 0]
DC = [0, 1, 0, -1]


class BatchedSnake:
    def __init__(self, n: int, seeds, device="cpu"):
        self.n = n
        self.device = torch.device(device)
        seeds = torch.as_tensor(seeds, dtype=torch.int64, device=self.device)
        self.B = seeds.shape[0]
        self.dr = torch.tensor(DR, device=self.device)
        self.dc = torch.tensor(DC, device=self.device)
        B, N = self.B, n
        dev = self.device
        self.grid = torch.zeros(B, N, N, dtype=torch.int32, device=dev)
        self.head_r = torch.zeros(B, dtype=torch.int64, device=dev)
        self.head_c = torch.zeros(B, dtype=torch.int64, device=dev)
        self.heading = torch.zeros(B, dtype=torch.int64, device=dev)
        self.length = torch.zeros(B, dtype=torch.int64, device=dev)
        self.food = torch.zeros(B, dtype=torch.int64, device=dev)
        self.food_counter = torch.zeros(B, dtype=torch.int64, device=dev)
        self.steps_since_food = torch.zeros(B, dtype=torch.int64, device=dev)
        self.steps = torch.zeros(B, dtype=torch.int64, device=dev)
        self.seed = torch.zeros(B, dtype=torch.int64, device=dev)
        self.done = torch.zeros(B, dtype=torch.bool, device=dev)
        self.won = torch.zeros(B, dtype=torch.bool, device=dev)
        self.death = torch.zeros(B, dtype=torch.int64, device=dev)
        # Start template: length 3 horizontal, head at centre, heading right.
        t = torch.zeros(N, N, dtype=torch.int32, device=dev)
        r, c = N // 2, N // 2
        t[r, c], t[r, c - 1], t[r, c - 2] = 3, 2, 1
        self._template = t
        self.reset_where(torch.ones(B, dtype=torch.bool, device=dev), seeds)

    # ------------------------------------------------------------------
    def reset_where(self, mask, seeds):
        """Restart games where ``mask`` is True, using ``seeds`` (full [B] tensor
        or a tensor with one seed per masked game)."""
        N = self.n
        seeds = torch.as_tensor(seeds, dtype=torch.int64, device=self.device)
        if seeds.shape[0] != self.B:
            full = self.seed.clone()
            full[mask] = seeds
            seeds = full
        m3 = mask[:, None, None]
        self.grid = torch.where(m3, self._template, self.grid)
        z = torch.zeros_like(self.length)
        self.head_r = torch.where(mask, z + N // 2, self.head_r)
        self.head_c = torch.where(mask, z + N // 2, self.head_c)
        self.heading = torch.where(mask, z + 1, self.heading)
        self.length = torch.where(mask, z + 3, self.length)
        self.food_counter = torch.where(mask, z, self.food_counter)
        self.steps_since_food = torch.where(mask, z, self.steps_since_food)
        self.steps = torch.where(mask, z, self.steps)
        self.seed = torch.where(mask, seeds, self.seed)
        self.done = self.done & ~mask
        self.won = self.won & ~mask
        self.death = torch.where(mask, z + DEATH_NONE, self.death)
        self._spawn_food(mask)

    def _spawn_food(self, mask):
        """Place food on the k-th empty cell (row-major) for games in ``mask``."""
        N = self.n
        flat = self.grid.view(self.B, N * N)
        empty = flat == 0
        num_empty = (N * N - self.length).clamp(min=1)
        k = hash32_torch(self.seed, self.food_counter) % num_empty
        csum = empty.to(torch.int64).cumsum(1)
        hit = empty & (csum == (k + 1)[:, None])
        idx = hit.to(torch.int8).argmax(1)
        self.food = torch.where(mask, idx, self.food)
        self.food_counter = torch.where(mask, self.food_counter + 1, self.food_counter)

    # ------------------------------------------------------------------
    def step(self, actions):
        """Apply relative actions [B] (0 left, 1 straight, 2 right) to live games.

        Returns ``(reward [B] float, done [B] bool)``; finished games stay frozen
        and get reward 0.
        """
        N, B = self.n, self.B
        alive = ~self.done
        actions = actions.to(torch.int64)
        heading = torch.where(alive, (self.heading + actions + 3) % 4, self.heading)
        nr = self.head_r + self.dr[heading]
        nc = self.head_c + self.dc[heading]
        wall = (nr < 0) | (nr >= N) | (nc < 0) | (nc >= N)
        idx = nr.clamp(0, N - 1) * N + nc.clamp(0, N - 1)
        flat = self.grid.view(B, N * N)
        cell = flat.gather(1, idx[:, None])[:, 0]
        eat = alive & ~wall & (idx == self.food)
        self_hit = ~wall & (cell >= 2)
        die = alive & (wall | self_hit)
        move = alive & ~die
        grow = move & eat
        slide = move & ~eat

        # Body update: decrement (sliding games only), then write the new head.
        flat = flat - (slide[:, None] & (flat > 0)).to(flat.dtype)
        length = self.length + grow.to(torch.int64)
        cur = flat.gather(1, idx[:, None])[:, 0]
        val = torch.where(move, length.to(flat.dtype), cur)
        flat = flat.scatter(1, idx[:, None], val[:, None])
        self.grid = flat.view(B, N, N)
        self.length = length
        self.heading = heading
        self.head_r = torch.where(move, nr, self.head_r)
        self.head_c = torch.where(move, nc, self.head_c)
        self.steps = self.steps + alive.to(torch.int64)

        ssf = torch.where(grow, torch.zeros_like(self.steps_since_food),
                          self.steps_since_food + slide.to(torch.int64))
        self.steps_since_food = ssf
        starve = slide & (ssf >= 2 * N * N)
        win = grow & (length == N * N)

        # New food for eaters that didn't win; no food on a full board.
        self._spawn_food(grow & ~win)
        self.food = torch.where(win, torch.full_like(self.food, -1), self.food)

        reward = (grow.float() * REWARD_EAT + win.float() * REWARD_WIN
                  + (die | starve).float() * REWARD_DIE)
        death = torch.where(wall & die, DEATH_WALL, DEATH_NONE)
        death = torch.where(self_hit & die, DEATH_SELF, death)
        death = torch.where(starve, DEATH_STARVE, death)
        self.death = torch.where(alive, death, self.death)
        self.won = self.won | win
        self.done = self.done | die | starve | win
        return reward, self.done.clone()

    # ------------------------------------------------------------------
    @property
    def tail_idx(self):
        N = self.n
        return (self.grid.view(self.B, N * N) == 1).to(torch.int8).argmax(1)

    def fill_fraction(self):
        return self.length.float() / (self.n * self.n)

    def state_dict(self):
        keys = ["grid", "head_r", "head_c", "heading", "length", "food", "food_counter",
                "steps_since_food", "steps", "seed", "done", "won", "death"]
        return {k: getattr(self, k).clone() for k in keys}

    def load_state_dict(self, d):
        for k, v in d.items():
            setattr(self, k, v.to(self.device))
