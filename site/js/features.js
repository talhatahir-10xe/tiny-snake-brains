// The 55 candidate inputs, identical to snakelab/features.py (checked by test_parity.mjs).
// Everything is relative to the heading: F = forward, L = left, R = right.
import { DR, DC } from "./game.js";
import { hash32, SALT_DECOY_NOISE, SALT_DECOY_GAUSS, SALT_DECOY_EPISODE } from "./rng.js";

const REL = [0, 3, 1]; // F, L, R as clockwise heading offsets
const TAGS = ["F", "L", "R"];
const VIEW = [];
for (let r = -2; r <= 2; r++) for (let c = -2; c <= 2; c++) if (r !== 0 || c !== 0) VIEW.push([r, c]);
const sgn = (v) => (v >= 0 ? "+" : "-") + Math.abs(v);

export const FEATURE_NAMES = [
  "danger_F", "danger_L", "danger_R",
  "wall_dist_F", "wall_dist_L", "wall_dist_R", "body_dist_F", "body_dist_L", "body_dist_R",
  "food_fwd", "food_side", "food_dist", "food_is_F", "food_is_L", "food_is_R",
  "space_F", "space_L", "space_R",
  "tail_fwd", "tail_side", "tail_dist", "tail_reach_F", "tail_reach_L", "tail_reach_R",
  "length_frac", "hunger", "head_row", "head_col",
  ...VIEW.map(([r, c]) => `view_r${sgn(r)}_c${sgn(c)}`),
  "decoy_noise", "decoy_gauss", "decoy_episode",
];

export const PLAIN = {
  danger_F: "danger ahead", danger_L: "danger on the left", danger_R: "danger on the right",
  wall_dist_F: "wall distance ahead", wall_dist_L: "wall distance left", wall_dist_R: "wall distance right",
  body_dist_F: "body distance ahead", body_dist_L: "body distance left", body_dist_R: "body distance right",
  food_fwd: "food ahead (+) / behind (−)", food_side: "food right (+) / left (−)", food_dist: "food distance",
  food_is_F: "food is ahead", food_is_L: "food is left", food_is_R: "food is right",
  space_F: "room if I go ahead", space_L: "room if I go left", space_R: "room if I go right",
  tail_fwd: "tail ahead (+) / behind (−)", tail_side: "tail right (+) / left (−)", tail_dist: "tail distance",
  tail_reach_F: "tail reachable ahead", tail_reach_L: "tail reachable left", tail_reach_R: "tail reachable right",
  length_frac: "my length", hunger: "hunger", head_row: "my row", head_col: "my column",
  decoy_noise: "decoy: noise", decoy_gauss: "decoy: gaussian", decoy_episode: "decoy: constant per game",
};
// r < 0 is ahead of the head, c > 0 is to its right (relative frame); same text as feature_spec.py
for (const [r, c] of VIEW) {
  const parts = [...(r < 0 ? [`${-r} ahead`] : r > 0 ? [`${r} behind`] : []),
                 ...(c > 0 ? [`${c} right`] : c < 0 ? [`${-c} left`] : [])];
  PLAIN[`view_r${sgn(r)}_c${sgn(c)}`] = `cell ${parts.join(", ")} blocked`;
}

// Returns an object {name: value} with all 55 features for the game's current state.
export function allFeatures(g) {
  const n = g.n, s = n - 1, grid = g.grid;
  const hr = g.headR, hc = g.headC, h = g.heading;
  const fr = DR[h], fc = DC[h], rr = DR[(h + 1) % 4], rc = DC[(h + 1) % 4];
  const inside = (r, c) => r >= 0 && r < n && c >= 0 && c < n;
  const out = {};
  const dirs = REL.map((k) => [DR[(h + k) % 4], DC[(h + k) % 4]]);

  dirs.forEach(([dr, dc], i) => {
    const t = TAGS[i];
    const r = hr + dr, c = hc + dc;
    out["danger_" + t] = !inside(r, c) || grid[r * n + c] >= 2 ? 1 : 0;
    let wd = 0, first = null;
    for (let d = 1; d < n; d++) {
      const r2 = hr + dr * d, c2 = hc + dc * d;
      if (!inside(r2, c2)) break;
      wd++;
      if (first === null && grid[r2 * n + c2] >= 1) first = d;
    }
    out["wall_dist_" + t] = wd / s;
    out["body_dist_" + t] = first === null ? 1 : first / s;
  });

  const offsets = (idx) => {
    const a = Math.floor(idx / n) - hr, b = (idx % n) - hc;
    return [a, b, a * fr + b * fc, a * rr + b * rc];
  };

  if (g.food >= 0) {
    const [a, b, fwd, side] = offsets(g.food);
    const man = Math.abs(a) + Math.abs(b);
    out.food_fwd = fwd / s; out.food_side = side / s; out.food_dist = man / (2 * s);
    dirs.forEach(([dr, dc], i) => {
      out["food_is_" + TAGS[i]] = Math.abs(a - dr) + Math.abs(b - dc) < man ? 1 : 0;
    });
  } else {
    for (const k of ["food_fwd", "food_side", "food_dist", "food_is_F", "food_is_L", "food_is_R"]) out[k] = 0;
  }

  const [ta, tb, tfwd, tside] = offsets(g.tailIdx);
  out.tail_fwd = tfwd / s; out.tail_side = tside / s; out.tail_dist = (Math.abs(ta) + Math.abs(tb)) / (2 * s);

  // Search features: flood fill after each hypothetical move.
  dirs.forEach(([dr, dc], i) => {
    const t = TAGS[i];
    const r = hr + dr, c = hc + dc;
    if (!inside(r, c) || grid[r * n + c] >= 2) { out["space_" + t] = 0; out["tail_reach_" + t] = 0; return; }
    const start = r * n + c;
    const eat = start === g.food;
    const free = new Uint8Array(n * n);
    let tailAfter = -1, nFree = 0;
    for (let k = 0; k < n * n; k++) {
      const v = grid[k];
      if (k !== start && (v === 0 || (v === 1 && !eat))) { free[k] = 1; nFree++; }
      if (v === (eat ? 1 : 2)) tailAfter = k;
    }
    const seen = new Uint8Array(n * n);
    const stack = [start];
    seen[start] = 1;
    let reached = 0, tailReached = 0;
    while (stack.length) {
      const k = stack.pop();
      const kr = Math.floor(k / n), kc = k % n;
      for (let d = 0; d < 4; d++) {
        const r2 = kr + DR[d], c2 = kc + DC[d];
        if (!inside(r2, c2)) continue;
        const k2 = r2 * n + c2;
        if (seen[k2] || !(free[k2] || k2 === tailAfter)) continue;
        seen[k2] = 1;
        if (free[k2]) reached++;
        if (k2 === tailAfter) tailReached = 1;
        stack.push(k2);
      }
    }
    out["space_" + t] = nFree > 0 ? reached / nFree : 0;
    out["tail_reach_" + t] = tailReached;
  });

  out.length_frac = g.length / (n * n);
  out.hunger = g.ssf / (2 * n * n);
  out.head_row = hr / s; out.head_col = hc / s;

  for (const [r, c] of VIEW) {
    const ar = hr - r * fr + c * rr, ac = hc - r * fc + c * rc;
    out[`view_r${sgn(r)}_c${sgn(c)}`] = !inside(ar, ac) || grid[ar * n + ac] >= 1 ? 1 : 0;
  }

  out.decoy_noise = hash32((g.seed ^ SALT_DECOY_NOISE) >>> 0, g.steps) / 4294967296;
  let u = 0;
  for (let i = 0; i < 4; i++) u += hash32((g.seed ^ SALT_DECOY_GAUSS) >>> 0, g.steps * 4 + i) / 4294967296;
  out.decoy_gauss = Math.max(-1, Math.min(1, (u - 2) / Math.sqrt(4 / 12) / 3));
  out.decoy_episode = hash32((g.seed ^ SALT_DECOY_EPISODE) >>> 0, 0) / 4294967296;
  return out;
}

export function featureVector(g, names) {
  const all = allFeatures(g);
  return names.map((k) => all[k]);
}
