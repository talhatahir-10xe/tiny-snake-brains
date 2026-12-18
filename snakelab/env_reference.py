"""Plain-Python single-game Snake. This file is the source of truth for the rules.

The batched PyTorch arena (``env_batched.py``) and the website (``site/js/game.js``)
must behave identically; ``tests/test_parity.py`` checks this step by step.

Rules (see README "Game rules"):
- N x N board, (row, col), (0, 0) top-left, cells flattened row-major.
- Start: length 3, head at (N//2, N//2), body to the left, heading right.
- Actions are relative: 0 = turn left, 1 = straight, 2 = turn right.
- Moving into a wall or the body kills. The tail cell counts as free (it moves
  this step); when eating the tail stays, but the food cell is never body, so
  eating can never collide with the tail.
- Eating grows by 1 and spawns new food on the k-th empty cell (row-major),
  k = hash32(seed, food_counter) mod num_empty.
- Win when length == N*N. Starve when steps_since_food >= 2*N*N.
- Rewards: +1 eat, -1 death (wall, self, starvation), +5 extra for winning.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

from .rng import hash32

# Headings: 0 = up, 1 = right, 2 = down, 3 = left (clockwise order).
DIRS = [(-1, 0), (0, 1), (1, 0), (0, -1)]

DEATH_NONE, DEATH_WALL, DEATH_SELF, DEATH_STARVE = 0, 1, 2, 3

REWARD_EAT, REWARD_DIE, REWARD_WIN = 1.0, -1.0, 5.0


def turn(heading: int, action: int) -> int:
    """Relative action -> new absolute heading."""
    return (heading + action - 1) % 4


@dataclass
class SnakeGame:
    n: int
    seed: int
    body: deque = field(default_factory=deque)  # body[0] = head, body[-1] = tail
    heading: int = 1
    food: int = -1
    food_counter: int = 0
    steps_since_food: int = 0
    steps: int = 0
    done: bool = False
    won: bool = False
    death: int = DEATH_NONE

    def __post_init__(self):
        n = self.n
        r, c = n // 2, n // 2
        self.body = deque([(r, c), (r, c - 1), (r, c - 2)])
        self.heading = 1
        self.food_counter = 0
        self._spawn_food()

    # --- helpers -----------------------------------------------------------
    @property
    def length(self) -> int:
        return len(self.body)

    @property
    def head(self):
        return self.body[0]

    @property
    def tail(self):
        return self.body[-1]

    def body_set(self):
        return set(self.body)

    def _spawn_food(self):
        n = self.n
        occupied = {r * n + c for r, c in self.body}
        empty = [i for i in range(n * n) if i not in occupied]
        if not empty:
            self.food = -1
            return
        k = hash32(self.seed, self.food_counter) % len(empty)
        self.food = empty[k]
        self.food_counter += 1

    def is_deadly(self, action: int) -> bool:
        """Would this relative action kill the snake right now (wall or body)?"""
        h = turn(self.heading, action)
        dr, dc = DIRS[h]
        r, c = self.head[0] + dr, self.head[1] + dc
        n = self.n
        if not (0 <= r < n and 0 <= c < n):
            return True
        eating = (r * n + c) == self.food
        body = list(self.body)
        blockers = body if eating else body[:-1]
        return (r, c) in set(blockers)

    # --- the step -----------------------------------------------------------
    def step(self, action: int):
        """Advance one step. Returns (reward, done)."""
        assert not self.done
        n = self.n
        self.heading = turn(self.heading, action)
        dr, dc = DIRS[self.heading]
        r, c = self.head[0] + dr, self.head[1] + dc
        self.steps += 1

        if not (0 <= r < n and 0 <= c < n):
            self.done, self.death = True, DEATH_WALL
            return REWARD_DIE, True

        eating = (r * n + c) == self.food
        # Tail moves this step unless eating; the food cell is never body.
        blockers = set(self.body) if eating else set(list(self.body)[:-1])
        if (r, c) in blockers:
            self.done, self.death = True, DEATH_SELF
            return REWARD_DIE, True

        self.body.appendleft((r, c))
        if eating:
            self.steps_since_food = 0
            if self.length == n * n:
                self.food = -1
                self.done, self.won = True, True
                return REWARD_EAT + REWARD_WIN, True
            self._spawn_food()
            return REWARD_EAT, False

        self.body.pop()
        self.steps_since_food += 1
        if self.steps_since_food >= 2 * n * n:
            self.done, self.death = True, DEATH_STARVE
            return REWARD_DIE, True
        return 0.0, False

    # --- views used by parity tests ------------------------------------------
    def body_age_grid(self):
        """Grid of 'steps until this cell frees': tail = 1, head = length."""
        n = self.n
        g = [[0] * n for _ in range(n)]
        L = self.length
        for i, (r, c) in enumerate(self.body):
            g[r][c] = L - i
        return g
