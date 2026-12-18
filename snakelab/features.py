"""The 55 candidate inputs, computed for a whole batch of games at once.

Everything is relative to the snake's heading: F = forward, L = left, R = right.
"Forward offset" is positive in the facing direction, "side offset" positive to
the snake's right. ``features_reference.py`` computes the same numbers with
plain Python loops; ``tests/test_parity.py`` checks they agree.

Performance notes:
- Each group uses a few batched gathers (all 3 directions, or all 24 view cells,
  at once) instead of Python loops over directions.
- The core functions take plain tensors (not the env object), so torch.compile
  can fuse them into a few kernels and reuse the compiled code for every new
  batch of games of the same shape.
- The flood fill runs in compiled chunks of N iterations; between chunks one
  cheap check decides whether every fill has converged.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as Fn

from .accel import Compiled
from .feature_spec import FEATURE_NAMES, GROUP_OF, GROUPS, INDEX
from .rng import hash32_torch, SALT_DECOY_NOISE, SALT_DECOY_GAUSS, SALT_DECOY_EPISODE

# Relative directions in F, L, R order, as clockwise heading offsets.
REL = [0, 3, 1]
DR = [-1, 0, 1, 0]
DC = [0, 1, 0, -1]
VIEW = [(int(nm[6:8]), int(nm[10:12])) for nm in GROUPS["view"]]

_CONSTS = {}


def _consts(n, device):
    key = (n, str(device))
    if key not in _CONSTS:
        t = lambda x: torch.tensor(x, device=device)
        _CONSTS[key] = (t(DR), t(DC), t(REL), torch.arange(1, n, device=device),
                        t([v[0] for v in VIEW]), t([v[1] for v in VIEW]))
    return _CONSTS[key]


def _gather(grid, n, r, c):
    """Grid values at coords r, c (shape [B, ...]); outside the board -> (0, True)."""
    B = grid.shape[0]
    out = (r < 0) | (r >= n) | (c < 0) | (c >= n)
    idx = (r.clamp(0, n - 1) * n + c.clamp(0, n - 1)).reshape(B, -1)
    v = grid.reshape(B, n * n).gather(1, idx).reshape(r.shape)
    return v.masked_fill(out, 0), out


# ----------------------------------------------------------------------------
# Search tier: flood fill
# ----------------------------------------------------------------------------
def _search_prep(grid, head_r, head_c, heading, food, dr, dc, rel):
    """Boards for the 3 hypothetical moves: what's passable, where the fill starts."""
    B, n, _ = grid.shape
    hs = (heading[:, None] + rel[None]) % 4
    nr, nc = head_r[:, None] + dr[hs], head_c[:, None] + dc[hs]
    v, out = _gather(grid, n, nr, nc)                                    # [B, 3]
    deadly = out | (v >= 2)
    idx = nr.clamp(0, n - 1) * n + nc.clamp(0, n - 1)
    eat = (idx == food[:, None]) & ~out
    flat = grid.reshape(B, 1, n * n)
    tail1, tail2, zero = flat == 1, flat == 2, flat == 0
    head_cell = torch.zeros(B, 3, n * n, dtype=torch.bool, device=grid.device).scatter(2, idx[..., None], True)
    free = (zero | (tail1 & ~eat[..., None])) & ~head_cell
    tail = torch.where(eat[..., None], tail1, tail2)
    passable = free | tail | head_cell
    return passable.reshape(B * 3, n, n), head_cell.reshape(B * 3, n, n), free, tail, deadly


def _fill_chunk(reach, passable, iters: int):
    """``iters`` rounds of 4-neighbour dilation, restricted to passable cells."""
    p8 = passable.to(torch.uint8)
    r = reach.to(torch.uint8)
    for _ in range(iters):
        q = Fn.pad(r, (1, 1, 1, 1))
        r = (r | q[:, :-2, 1:-1] | q[:, 2:, 1:-1] | q[:, 1:-1, :-2] | q[:, 1:-1, 2:]) & p8
    return r.bool()


def _search_post(reach, free, tail, deadly):
    B = free.shape[0]
    reach = reach.reshape(B, 3, -1)
    n_free = free.sum(2).float()
    sp = (reach & free).sum(2).float() / n_free.clamp(min=1)
    tr = (reach & tail).any(2).float()
    return sp.masked_fill(deadly, 0.0), tr.masked_fill(deadly, 0.0)


_prep_c = Compiled(_search_prep)
_chunk_c = Compiled(_fill_chunk)
_post_c = Compiled(_search_post)


def flood_fill(passable, start, device=None):
    """4-neighbour flood fill. passable, start: bool [M, N, N]. Returns reach."""
    M, n, _ = passable.shape
    device = device or passable.device
    reach = start & passable
    it = 0
    while True:
        new = _chunk_c(device, reach, passable, n)
        it += n
        if it >= n * n or torch.equal(new, reach):
            return new
        reach = new


def search_features(env):
    dr, dc, rel, *_ = _consts(env.n, env.grid.device)
    dev = env.grid.device
    passable, start, free, tail, deadly = _prep_c(dev, env.grid, env.head_r, env.head_c, env.heading,
                                                  env.food, dr, dc, rel)
    reach = flood_fill(passable, start, dev)
    return _post_c(dev, reach, free, tail, deadly)


# ----------------------------------------------------------------------------
# Everything else
# ----------------------------------------------------------------------------
def _core(grid, head_r, head_c, heading, food, length, ssf, seed, steps, sp, tr,
          dr, dc, rel, d, vr, vc, groups: tuple):
    """All non-search features. Returns [B, 55] with zeros for groups not requested."""
    B, n, _ = grid.shape
    dev = grid.device
    s = float(n - 1)
    h = heading
    fr, fc = dr[h], dc[h]
    rh = (h + 1) % 4
    rr, rc = dr[rh], dc[rh]
    hr, hc = head_r, head_c
    hs = (h[:, None] + rel[None]) % 4
    ddr, ddc = dr[hs], dc[hs]                                            # [B, 3]
    parts = {}

    if "danger" in groups:
        v, o = _gather(grid, n, hr[:, None] + ddr, hc[:, None] + ddc)
        parts["danger"] = (o | (v >= 2)).float()

    if "rays" in groups:
        r = hr[:, None, None] + ddr[:, :, None] * d
        c = hc[:, None, None] + ddc[:, :, None] * d
        v, o = _gather(grid, n, r, c)                                    # [B, 3, N-1]
        wall = (~o).sum(2).float() / s
        body = (~o) & (v >= 1)
        first = torch.where(body, d.expand_as(body), n).min(2).values
        bd = torch.where(first >= n, 1.0, first.float() / s)
        parts["rays"] = torch.cat([wall, bd], 1)

    def offsets(target_idx):
        a, b = target_idx // n - hr, target_idx % n - hc
        return a, b, a * fr + b * fc, a * rr + b * rc

    if "food" in groups:
        has = food >= 0
        a, b, fwd, side = offsets(food.clamp(min=0))
        man = a.abs() + b.abs()
        nm = (a[:, None] - ddr).abs() + (b[:, None] - ddc).abs()
        is_ = ((nm < man[:, None]) & has[:, None]).float()
        base = torch.stack([fwd.float() / s, side.float() / s, man.float() / (2 * s)], 1) * has[:, None]
        parts["food"] = torch.cat([base, is_], 1)

    if "space" in groups:
        parts["space"] = sp

    if "tail" in groups:
        tidx = (grid.reshape(B, n * n) == 1).to(torch.uint8).argmax(1)
        a, b, fwd, side = offsets(tidx)
        base = torch.stack([fwd.float() / s, side.float() / s, (a.abs() + b.abs()).float() / (2 * s)], 1)
        parts["tail"] = torch.cat([base, tr], 1)

    if "self" in groups:
        parts["self"] = torch.stack([length.float() / (n * n), ssf.float() / (2 * n * n),
                                     hr.float() / s, hc.float() / s], 1)

    if "view" in groups:
        ar = hr[:, None] - vr * fr[:, None] + vc * rr[:, None]
        ac = hc[:, None] - vr * fc[:, None] + vc * rc[:, None]
        v, o = _gather(grid, n, ar, ac)
        parts["view"] = (o | (v >= 1)).float()

    if "decoy" in groups:
        noise = hash32_torch(seed ^ SALT_DECOY_NOISE, steps).double() / 4294967296.0
        i4 = steps[:, None] * 4 + torch.arange(4, device=dev)
        u = (hash32_torch((seed ^ SALT_DECOY_GAUSS)[:, None], i4).double() / 4294967296.0).sum(1)
        g = ((u - 2.0) / math.sqrt(4.0 / 12.0) / 3.0).clamp(-1, 1)
        ep = hash32_torch(seed ^ SALT_DECOY_EPISODE, torch.zeros_like(steps)).double() / 4294967296.0
        parts["decoy"] = torch.stack([noise, g, ep], 1).float()

    return torch.cat([parts[g] if g in parts else torch.zeros(B, len(GROUPS[g]), device=dev)
                      for g in GROUPS], 1)


_core_c = Compiled(_core)
_IDX = {}


def _index_tensor(names, dev):
    key = (names, str(dev))
    if key not in _IDX:
        _IDX[key] = torch.tensor([INDEX[f] for f in names], device=dev)
    return _IDX[key]


def compute_features(env, names=None):
    """Feature matrix [B, len(names)] (float32) for the requested feature names.

    Only the groups needed are computed; the flood fill (the most expensive
    part) runs only if a search-tier feature is requested.
    """
    names = tuple(names) if names is not None else tuple(FEATURE_NAMES)
    groups = {GROUP_OF[f] for f in names}
    if any(f.startswith("tail_reach") for f in names) or "space" in groups:
        groups |= {"space", "tail"}
    groups = tuple(sorted(groups))
    dev = env.grid.device
    dr, dc, rel, d, vr, vc = _consts(env.n, dev)
    if "space" in groups:
        sp, tr = search_features(env)
    else:
        sp = tr = torch.zeros(env.B, 3, device=dev)
    full = _core_c(dev, env.grid, env.head_r, env.head_c, env.heading, env.food, env.length,
                   env.steps_since_food, env.seed, env.steps, sp, tr, dr, dc, rel, d, vr, vc, groups)
    if names == tuple(FEATURE_NAMES):
        return full
    return full[:, _index_tensor(names, dev)]
