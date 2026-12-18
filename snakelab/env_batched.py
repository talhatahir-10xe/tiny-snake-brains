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

from .accel import Compiled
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
        idx = _spawn(self.grid, self.length, self.seed, self.food_counter, self.n)
        self.food = torch.where(mask, idx, self.food)
        self.food_counter = torch.where(mask, self.food_counter + 1, self.food_counter)

    # ------------------------------------------------------------------
    def step(self, actions):
        """Apply relative actions [B] (0 left, 1 straight, 2 right) to live games.

        Returns ``(reward [B] float, done [B] bool)``; finished games stay frozen
        and get reward 0.
        """
        out = _step_c(self.device, self.grid, self.head_r, self.head_c, self.heading, self.length,
                      self.food, self.food_counter, self.steps_since_food, self.steps, self.seed,
                      self.done, self.won, self.death, actions.to(torch.int64), self.dr, self.dc, self.n)
        (self.grid, self.head_r, self.head_c, self.heading, self.length, self.food, self.food_counter,
         self.steps_since_food, self.steps, self.done, self.won, self.death, reward) = out
        return reward, self.done

    # ------------------------------------------------------------------
    @property
    def tail_idx(self):
        N = self.n
        return (self.grid.reshape(self.B, N * N) == 1).to(torch.uint8).argmax(1)

    def fill_fraction(self):
        return self.length.float() / (self.n * self.n)

    def state_dict(self):
        keys = ["grid", "head_r", "head_c", "heading", "length", "food", "food_counter",
                "steps_since_food", "steps", "seed", "done", "won", "death"]
        return {k: getattr(self, k).clone() for k in keys}

    def load_state_dict(self, d):
        for k, v in d.items():
            setattr(self, k, v.to(self.device))


def _spawn(grid, length, seed, food_counter, n):
    """Index of the k-th empty cell (row-major), k = hash32(seed, food_counter) mod #empty."""
    B = grid.shape[0]
    flat = grid.reshape(B, n * n)
    empty = flat == 0
    num_empty = (n * n - length).clamp(min=1)
    k = hash32_torch(seed, food_counter) % num_empty
    csum = empty.to(torch.int64).cumsum(1)
    hit = empty & (csum == (k + 1)[:, None])
    return hit.to(torch.uint8).argmax(1)


def _step_impl(grid, head_r, head_c, heading, length, food, food_counter, ssf, steps, seed,
               done, won, death, actions, dr, dc, n: int):
    B = grid.shape[0]
    alive = ~done
    heading = torch.where(alive, (heading + actions + 3) % 4, heading)
    nr = head_r + dr[heading]
    nc = head_c + dc[heading]
    wall = (nr < 0) | (nr >= n) | (nc < 0) | (nc >= n)
    idx = nr.clamp(0, n - 1) * n + nc.clamp(0, n - 1)
    flat = grid.reshape(B, n * n)
    cell = flat.gather(1, idx[:, None])[:, 0]
    eat = alive & ~wall & (idx == food)
    self_hit = ~wall & (cell >= 2)
    die = alive & (wall | self_hit)
    move = alive & ~die
    grow = move & eat
    slide = move & ~eat

    # Body update: decrement (sliding games only), then write the new head.
    flat = flat - (slide[:, None] & (flat > 0)).to(flat.dtype)
    length = length + grow.to(torch.int64)
    cur = flat.gather(1, idx[:, None])[:, 0]
    val = torch.where(move, length.to(flat.dtype), cur)
    flat = flat.scatter(1, idx[:, None], val[:, None])
    grid = flat.reshape(B, n, n)
    head_r = torch.where(move, nr, head_r)
    head_c = torch.where(move, nc, head_c)
    steps = steps + alive.to(torch.int64)
    ssf = torch.where(grow, torch.zeros_like(ssf), ssf + slide.to(torch.int64))
    starve = slide & (ssf >= 2 * n * n)
    win = grow & (length == n * n)

    # New food for eaters that didn't win; no food on a full board.
    spawn = grow & ~win
    new_food = _spawn(grid, length, seed, food_counter, n)
    food = torch.where(spawn, new_food, food)
    food_counter = food_counter + spawn.to(torch.int64)
    food = torch.where(win, torch.full_like(food, -1), food)

    reward = (grow.float() * REWARD_EAT + win.float() * REWARD_WIN
              + (die | starve).float() * REWARD_DIE)
    dcode = torch.where(wall & die, DEATH_WALL, DEATH_NONE)
    dcode = torch.where(self_hit & die, DEATH_SELF, dcode)
    dcode = torch.where(starve, DEATH_STARVE, dcode)
    death = torch.where(alive, dcode, death)
    won = won | win
    done = done | die | starve | win
    return grid, head_r, head_c, heading, length, food, food_counter, ssf, steps, done, won, death, reward


_step_c = Compiled(_step_impl)
