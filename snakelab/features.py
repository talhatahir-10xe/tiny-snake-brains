"""The 55 candidate inputs, computed for a whole batch of games at once.

Everything is relative to the snake's heading: F = forward, L = left, R = right.
"Forward offset" is positive in the facing direction, "side offset" positive to
the snake's right. ``features_reference.py`` computes the same numbers with
plain Python loops; ``tests/test_parity.py`` checks they agree.
"""
from __future__ import annotations

import math

import torch

from .feature_spec import FEATURE_NAMES, GROUP_OF, GROUPS, INDEX
from .rng import hash32_torch, SALT_DECOY_NOISE, SALT_DECOY_GAUSS, SALT_DECOY_EPISODE

DR = torch.tensor([-1, 0, 1, 0])
DC = torch.tensor([0, 1, 0, -1])
# Relative directions in F, L, R order, as heading offsets (clockwise).
REL = [0, 3, 1]


def _dirs(env):
    dr, dc = env.dr, env.dc
    hs = [(env.heading + k) % 4 for k in REL]
    return [(dr[h], dc[h]) for h in hs]


def _frame(env):
    h = env.heading
    fr, fc = env.dr[h], env.dc[h]
    rh = (h + 1) % 4
    rr, rc = env.dr[rh], env.dc[rh]
    return fr, fc, rr, rc


def _cell(env, r, c):
    """Grid value at (r, c) and an out-of-board mask (value 0 where outside)."""
    N = env.n
    out = (r < 0) | (r >= N) | (c < 0) | (c >= N)
    idx = r.clamp(0, N - 1) * N + c.clamp(0, N - 1)
    flat = env.grid.reshape(env.B, N * N)
    if idx.dim() == 1:
        v = flat.gather(1, idx[:, None])[:, 0]
    else:
        v = flat.gather(1, idx.reshape(env.B, -1)).reshape(idx.shape)
    return torch.where(out, torch.zeros_like(v), v), out


def flood_fill(passable, start, check_every=None):
    """4-neighbour flood fill. passable, start: bool [M, N, N]. Returns reach."""
    M, N, _ = passable.shape
    check_every = check_every or N
    reach = start & passable
    pad = torch.zeros(M, N + 2, N + 2, dtype=torch.bool, device=passable.device)
    it = 0
    while True:
        for _ in range(check_every):
            pad[:, 1:-1, 1:-1] = reach
            grown = (reach | pad[:, :-2, 1:-1] | pad[:, 2:, 1:-1]
                     | pad[:, 1:-1, :-2] | pad[:, 1:-1, 2:]) & passable
            prev, reach = reach, grown
            it += 1
        if torch.equal(prev, reach) or it >= N * N:
            return reach


def _search_features(env):
    """space_F/L/R and tail_reach_F/L/R via one batched flood fill per direction."""
    N, B = env.n, env.B
    flat = env.grid.reshape(B, N * N)
    tail1 = flat == 1
    tail2 = flat == 2
    zero = flat == 0
    space, treach = [], []
    passables, starts, frees, tails, deadlies = [], [], [], [], []
    for dr, dc in _dirs(env):
        nr, nc = env.head_r + dr, env.head_c + dc
        v, out = _cell(env, nr, nc)
        deadly = out | (v >= 2)
        idx = nr.clamp(0, N - 1) * N + nc.clamp(0, N - 1)
        eat = (idx == env.food) & ~out
        head_cell = torch.zeros_like(zero).scatter(1, idx[:, None], True)
        free_after = (zero | (tail1 & ~eat[:, None])) & ~head_cell
        tail_after = torch.where(eat[:, None], tail1, tail2)
        passables.append(free_after | tail_after | head_cell)
        starts.append(head_cell)
        frees.append(free_after)
        tails.append(tail_after)
        deadlies.append(deadly)
    P = torch.stack(passables, 1).reshape(B * 3, N, N)
    S = torch.stack(starts, 1).reshape(B * 3, N, N)
    reach = flood_fill(P, S).reshape(B, 3, N * N)
    free = torch.stack(frees, 1)
    tail = torch.stack(tails, 1)
    dead = torch.stack(deadlies, 1)
    n_free = free.sum(2).float()
    n_reach = (reach & free).sum(2).float()
    sp = torch.where(n_free > 0, n_reach / n_free.clamp(min=1), torch.zeros_like(n_free))
    tr = (reach & tail).any(2).float()
    sp = torch.where(dead, torch.zeros_like(sp), sp)
    tr = torch.where(dead, torch.zeros_like(tr), tr)
    return sp, tr


_CACHE = {}


def _consts(n, device):
    key = (n, str(device))
    if key not in _CACHE:
        view = [(int(nm[6:8]), int(nm[10:12])) for nm in GROUPS["view"]]
        _CACHE[key] = {
            "rel": torch.tensor(REL, device=device),
            "d": torch.arange(1, n, device=device),
            "vr": torch.tensor([v[0] for v in view], device=device),
            "vc": torch.tensor([v[1] for v in view], device=device),
        }
    return _CACHE[key]


def _gather(env, r, c):
    """Grid values at integer coords r, c of shape [B, ...]; out-of-board -> (0, True)."""
    N, B = env.n, env.B
    out = (r < 0) | (r >= N) | (c < 0) | (c >= N)
    idx = (r.clamp(0, N - 1) * N + c.clamp(0, N - 1)).reshape(B, -1)
    v = env.grid.reshape(B, N * N).gather(1, idx).reshape(r.shape)
    return v.masked_fill(out, 0), out


def compute_features(env, names=None):
    """Feature matrix [B, len(names)] (float32) for the requested names.

    Each group is computed with a handful of batched gathers (all directions or
    all view cells at once), so the cost barely depends on the batch size. Only
    the groups needed by ``names`` are computed; the flood fill (the most
    expensive part) runs only if a search-tier feature is requested.
    """
    names = list(names) if names is not None else FEATURE_NAMES
    groups = {GROUP_OF[f] for f in names}
    if any(f.startswith("tail_reach") for f in names):
        groups.add("space")
    if groups == {GROUP_OF[f] for f in FEATURE_NAMES} or len(names) == len(FEATURE_NAMES):
        pass
    N, B = env.n, env.B
    dev = env.grid.device
    k = _consts(N, dev)
    s = float(N - 1)
    h = env.heading
    fr, fc = env.dr[h], env.dc[h]
    rh = (h + 1) % 4
    rr, rc = env.dr[rh], env.dc[rh]
    hr, hc = env.head_r, env.head_c
    hs = (h[:, None] + k["rel"][None]) % 4            # [B, 3] headings for F, L, R
    ddr, ddc = env.dr[hs], env.dc[hs]                  # [B, 3]
    parts = {}

    if "danger" in groups:
        v, o = _gather(env, hr[:, None] + ddr, hc[:, None] + ddc)
        parts["danger"] = (o | (v >= 2)).float()

    if "rays" in groups:
        d = k["d"]
        r = hr[:, None, None] + ddr[:, :, None] * d
        c = hc[:, None, None] + ddc[:, :, None] * d
        v, o = _gather(env, r, c)                       # [B, 3, N-1]
        wall = (~o).sum(2).float() / s
        body = (~o) & (v >= 1)
        first = torch.where(body, d.expand_as(body), N).min(2).values
        bd = torch.where(first >= N, 1.0, first.float() / s)
        parts["rays"] = torch.cat([wall, bd], 1)

    def offsets(target_idx):
        dr, dc = target_idx // N - hr, target_idx % N - hc
        return dr, dc, dr * fr + dc * fc, dr * rr + dc * rc

    if "food" in groups:
        has = (env.food >= 0)
        dr, dc, fwd, side = offsets(env.food.clamp(min=0))
        man = dr.abs() + dc.abs()
        nm = (dr[:, None] - ddr).abs() + (dc[:, None] - ddc).abs()
        is_ = ((nm < man[:, None]) & has[:, None]).float()
        base = torch.stack([fwd.float() / s, side.float() / s, man.float() / (2 * s)], 1) * has[:, None]
        parts["food"] = torch.cat([base, is_], 1)

    if "space" in groups:
        sp, tr = _search_features(env)
        parts["space"] = sp
        tail_reach = tr
    if "tail" in groups:
        dr, dc, fwd, side = offsets(env.tail_idx)
        base = torch.stack([fwd.float() / s, side.float() / s, (dr.abs() + dc.abs()).float() / (2 * s)], 1)
        if "space" not in groups:
            tail_reach = torch.zeros(B, 3, device=dev)
        parts["tail"] = torch.cat([base, tail_reach], 1)

    if "self" in groups:
        parts["self"] = torch.stack([env.length.float() / (N * N), env.steps_since_food.float() / (2 * N * N),
                                     hr.float() / s, hc.float() / s], 1)

    if "view" in groups:
        vr, vc = k["vr"], k["vc"]
        ar = hr[:, None] - vr * fr[:, None] + vc * rr[:, None]
        ac = hc[:, None] - vr * fc[:, None] + vc * rc[:, None]
        v, o = _gather(env, ar, ac)
        parts["view"] = (o | (v >= 1)).float()

    if "decoy" in groups:
        seed, steps = env.seed, env.steps
        noise = hash32_torch(seed ^ SALT_DECOY_NOISE, steps).double() / 4294967296.0
        i4 = steps[:, None] * 4 + torch.arange(4, device=dev)
        u = (hash32_torch((seed ^ SALT_DECOY_GAUSS)[:, None], i4).double() / 4294967296.0).sum(1)
        g = ((u - 2.0) / math.sqrt(4.0 / 12.0) / 3.0).clamp(-1, 1)
        ep = hash32_torch(seed ^ SALT_DECOY_EPISODE, torch.zeros_like(steps)).double() / 4294967296.0
        parts["decoy"] = torch.stack([noise, g, ep], 1).float()

    full = torch.cat([parts[g] if g in parts else torch.zeros(B, len(GROUPS[g]), device=dev)
                      for g in GROUPS], 1)
    if names == FEATURE_NAMES:
        return full
    return full[:, _index_tensor(tuple(names), dev)]


_IDX = {}


def _index_tensor(names, dev):
    key = (names, str(dev))
    if key not in _IDX:
        _IDX[key] = torch.tensor([INDEX[f] for f in names], device=dev)
    return _IDX[key]
