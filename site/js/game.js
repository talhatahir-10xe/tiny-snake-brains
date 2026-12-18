// Snake rules, identical to snakelab/env_reference.py and env_batched.py.
// Body representation: grid[i] = steps until that cell frees (tail = 1, head = length, 0 = empty).
import { hash32 } from "./rng.js";

export const DR = [-1, 0, 1, 0]; // headings: 0 up, 1 right, 2 down, 3 left
export const DC = [0, 1, 0, -1];
export const DEATH = { NONE: 0, WALL: 1, SELF: 2, STARVE: 3 };

export class Game {
  constructor(n, seed) {
    this.n = n;
    this.seed = seed >>> 0;
    this.grid = new Int32Array(n * n);
    const r = n >> 1, c = n >> 1;
    this.grid[r * n + c] = 3;
    this.grid[r * n + c - 1] = 2;
    this.grid[r * n + c - 2] = 1;
    this.headR = r; this.headC = c; this.heading = 1; this.length = 3;
    this.foodCounter = 0; this.ssf = 0; this.steps = 0;
    this.done = false; this.won = false; this.death = DEATH.NONE;
    this.food = this.spawn();
  }

  spawn() {
    const n = this.n;
    const numEmpty = n * n - this.length;
    if (numEmpty <= 0) return -1;
    const k = hash32(this.seed, this.foodCounter) % numEmpty;
    this.foodCounter += 1;
    let seen = 0;
    for (let i = 0; i < n * n; i++) {
      if (this.grid[i] === 0) {
        if (seen === k) return i;
        seen++;
      }
    }
    return -1;
  }

  get tailIdx() {
    return this.grid.indexOf(1);
  }

  // action: 0 = turn left, 1 = straight, 2 = turn right. Returns reward.
  step(action) {
    if (this.done) return 0;
    const n = this.n;
    this.heading = (this.heading + action + 3) % 4;
    const nr = this.headR + DR[this.heading], nc = this.headC + DC[this.heading];
    this.steps += 1;
    if (nr < 0 || nr >= n || nc < 0 || nc >= n) {
      this.done = true; this.death = DEATH.WALL; return -1;
    }
    const idx = nr * n + nc;
    const eat = idx === this.food;
    if (this.grid[idx] >= 2) { // the tail (value 1) moves this step, so it's free
      this.done = true; this.death = DEATH.SELF; return -1;
    }
    if (!eat) {
      for (let i = 0; i < n * n; i++) if (this.grid[i] > 0) this.grid[i] -= 1;
    } else {
      this.length += 1;
    }
    this.grid[idx] = this.length;
    this.headR = nr; this.headC = nc;
    if (eat) {
      this.ssf = 0;
      if (this.length === n * n) {
        this.food = -1; this.done = true; this.won = true; return 6;
      }
      this.food = this.spawn();
      return 1;
    }
    this.ssf += 1;
    if (this.ssf >= 2 * n * n) {
      this.done = true; this.death = DEATH.STARVE; return -1;
    }
    return 0;
  }

  // Convert an absolute direction (0 up, 1 right, 2 down, 3 left) into a relative
  // action. A 180-degree reversal is ignored (treated as "straight").
  relativeAction(absDir) {
    const d = (absDir - this.heading + 4) % 4;
    if (d === 0) return 1;
    if (d === 1) return 2;
    if (d === 3) return 0;
    return 1;
  }

  // Body cells from head to tail (for drawing).
  bodyCells() {
    const cells = [];
    for (let i = 0; i < this.grid.length; i++) if (this.grid[i] > 0) cells.push([i, this.grid[i]]);
    cells.sort((a, b) => b[1] - a[1]);
    return cells.map(([i]) => i);
  }
}

// Hamiltonian cycle (same construction as snakelab/baselines.py).
export function hamiltonianTable(n) {
  const order = [];
  for (let r = 0; r < n; r++) {
    if (r % 2 === 0) for (let c = 1; c < n; c++) order.push([r, c]);
    else for (let c = n - 1; c > 0; c--) order.push([r, c]);
  }
  for (let r = n - 1; r >= 0; r--) order.push([r, 0]);
  if ((n >> 1) % 2 === 1) for (const p of order) p[0] = n - 1 - p[0];
  const succ = new Array(n * n);
  for (let i = 0; i < order.length; i++) {
    const [r, c] = order[i];
    const [r2, c2] = order[(i + 1) % order.length];
    for (let d = 0; d < 4; d++) if (DR[d] === r2 - r && DC[d] === c2 - c) succ[r * n + c] = d;
  }
  return succ;
}
