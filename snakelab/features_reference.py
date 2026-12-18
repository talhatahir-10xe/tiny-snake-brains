"""The same 55 features as ``features.py``, written as plain Python loops over a
single ``SnakeGame``. Slow but easy to read; used to check the batched version."""
from __future__ import annotations

import math
from collections import deque

from .env_reference import DIRS
from .feature_spec import FEATURE_NAMES, GROUPS
from .rng import hash32, SALT_DECOY_NOISE, SALT_DECOY_GAUSS, SALT_DECOY_EPISODE

REL = [0, 3, 1]  # F, L, R as clockwise heading offsets


def features(g, names=None):
    names = names or FEATURE_NAMES
    n = g.n
    s = float(n - 1)
    grid = g.body_age_grid()
    hr, hc = g.head
    h = g.heading
    fr, fc = DIRS[h]
    rr, rc = DIRS[(h + 1) % 4]
    dirs = [DIRS[(h + k) % 4] for k in REL]
    inside = lambda r, c: 0 <= r < n and 0 <= c < n
    out = {}

    for tag, (dr, dc) in zip("FLR", dirs):
        r, c = hr + dr, hc + dc
        out[f"danger_{tag}"] = 1.0 if (not inside(r, c) or grid[r][c] >= 2) else 0.0

        wd = 0
        first = None
        for d in range(1, n):
            r2, c2 = hr + dr * d, hc + dc * d
            if not inside(r2, c2):
                break
            wd += 1
            if first is None and grid[r2][c2] >= 1:
                first = d
        out[f"wall_dist_{tag}"] = wd / s
        out[f"body_dist_{tag}"] = 1.0 if first is None else first / s

    def offsets(idx):
        tr, tc = divmod(idx, n)
        dr, dc = tr - hr, tc - hc
        return dr, dc, dr * fr + dc * fc, dr * rr + dc * rc

    if g.food >= 0:
        dr, dc, fwd, side = offsets(g.food)
        man = abs(dr) + abs(dc)
        out["food_fwd"], out["food_side"], out["food_dist"] = fwd / s, side / s, man / (2 * s)
        for tag, (ddr, ddc) in zip("FLR", dirs):
            out[f"food_is_{tag}"] = 1.0 if abs(dr - ddr) + abs(dc - ddc) < man else 0.0
    else:
        for f in GROUPS["food"]:
            out[f] = 0.0

    tr, tc = g.tail
    dr, dc, fwd, side = offsets(tr * n + tc)
    out["tail_fwd"], out["tail_side"], out["tail_dist"] = fwd / s, side / s, (abs(dr) + abs(dc)) / (2 * s)

    # Search features: one flood fill per direction.
    for tag, (dr, dc) in zip("FLR", dirs):
        r, c = hr + dr, hc + dc
        if not inside(r, c) or grid[r][c] >= 2:
            out[f"space_{tag}"] = 0.0
            out[f"tail_reach_{tag}"] = 0.0
            continue
        eat = (r * n + c) == g.food
        free = set()
        tail_after = None
        for rr2 in range(n):
            for cc2 in range(n):
                v = grid[rr2][cc2]
                if v == 0 or (v == 1 and not eat):
                    free.add((rr2, cc2))
                if v == (1 if eat else 2):
                    tail_after = (rr2, cc2)
        free.discard((r, c))
        passable = free | {tail_after, (r, c)}
        seen = {(r, c)}
        q = deque([(r, c)])
        while q:
            a, b = q.popleft()
            for ddr, ddc in DIRS:
                nb = (a + ddr, b + ddc)
                if nb in passable and nb not in seen:
                    seen.add(nb)
                    q.append(nb)
        out[f"space_{tag}"] = (len(seen & free) / len(free)) if free else 0.0
        out[f"tail_reach_{tag}"] = 1.0 if tail_after in seen else 0.0

    out["length_frac"] = g.length / (n * n)
    out["hunger"] = g.steps_since_food / (2 * n * n)
    out["head_row"], out["head_col"] = hr / s, hc / s

    for name in GROUPS["view"]:
        r, c = int(name[6:8]), int(name[10:12])
        ar, ac = hr + (-r) * fr + c * rr, hc + (-r) * fc + c * rc
        out[name] = 1.0 if (not inside(ar, ac) or grid[ar][ac] >= 1) else 0.0

    out["decoy_noise"] = hash32(g.seed ^ SALT_DECOY_NOISE, g.steps) / 4294967296.0
    u = sum(hash32(g.seed ^ SALT_DECOY_GAUSS, g.steps * 4 + i) / 4294967296.0 for i in range(4))
    out["decoy_gauss"] = max(-1.0, min(1.0, (u - 2.0) / math.sqrt(4.0 / 12.0) / 3.0))
    out["decoy_episode"] = hash32(g.seed ^ SALT_DECOY_EPISODE, 0) / 4294967296.0
    return [out[f] for f in names]
