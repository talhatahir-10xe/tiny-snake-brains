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


def compute_features(env, names=None):
    """Feature matrix [B, len(names)] (float32) for the requested names.

    Only the groups needed by ``names`` are computed; the flood fill (the most
    expensive part) runs only if a search-tier feature is requested.
    """
    names = list(names) if names is not None else FEATURE_NAMES
    groups = {GROUP_OF[f] for f in names}
    if any(f.startswith("tail_reach") for f in names):
        groups.add("space")
    N, B = env.n, env.B
    dev = env.grid.device
    out = {}
    s = float(N - 1)
    fr, fc, rr, rc = _frame(env)
    hr, hc = env.head_r, env.head_c

    if "danger" in groups:
        for name, (dr, dc) in zip(["danger_F", "danger_L", "danger_R"], _dirs(env)):
            v, o = _cell(env, hr + dr, hc + dc)
            out[name] = (o | (v >= 2)).float()

    if "rays" in groups:
        d = torch.arange(1, N, device=dev)
        for tag, (dr, dc) in zip("FLR", _dirs(env)):
            r = hr[:, None] + dr[:, None] * d[None]
            c = hc[:, None] + dc[:, None] * d[None]
            v, o = _cell(env, r, c)
            valid = ~o
            out[f"wall_dist_{tag}"] = valid.sum(1).float() / s
            body = valid & (v >= 1)
            first = torch.where(body, d[None].expand_as(body), torch.full_like(body, N, dtype=torch.int64)).min(1).values
            out[f"body_dist_{tag}"] = torch.where(first >= N, torch.ones_like(first, dtype=torch.float32), first.float() / s)

    def offsets(target_idx):
        tr_, tc_ = target_idx // N, target_idx % N
        dr, dc = tr_ - hr, tc_ - hc
        fwd = dr * fr + dc * fc
        side = dr * rr + dc * rc
        return dr, dc, fwd, side

    if "food" in groups:
        has = env.food >= 0
        fidx = env.food.clamp(min=0)
        dr, dc, fwd, side = offsets(fidx)
        man = dr.abs() + dc.abs()
        hf = has.float()
        out["food_fwd"] = fwd.float() / s * hf
        out["food_side"] = side.float() / s * hf
        out["food_dist"] = man.float() / (2 * s) * hf
        for tag, (ddr, ddc) in zip("FLR", _dirs(env)):
            nm = (dr - ddr).abs() + (dc - ddc).abs()
            out[f"food_is_{tag}"] = ((nm < man) & has).float()

    if "tail" in groups:
        tidx = env.tail_idx
        dr, dc, fwd, side = offsets(tidx)
        out["tail_fwd"] = fwd.float() / s
        out["tail_side"] = side.float() / s
        out["tail_dist"] = (dr.abs() + dc.abs()).float() / (2 * s)

    if "space" in groups:
        sp, tr = _search_features(env)
        for i, tag in enumerate("FLR"):
            out[f"space_{tag}"] = sp[:, i]
            out[f"tail_reach_{tag}"] = tr[:, i]

    if "self" in groups:
        out["length_frac"] = env.length.float() / (N * N)
        out["hunger"] = env.steps_since_food.float() / (2 * N * N)
        out["head_row"] = hr.float() / s
        out["head_col"] = hc.float() / s

    if "view" in groups:
        for name in GROUPS["view"]:
            r = int(name[6:8]); c = int(name[10:12])
            # Rotated frame: row -r means "ahead"; col +c means "to the right".
            ar = hr + (-r) * fr + c * rr
            ac = hc + (-r) * fc + c * rc
            v, o = _cell(env, ar, ac)
            out[name] = (o | (v >= 1)).float()

    if "decoy" in groups:
        seed, steps = env.seed, env.steps
        out["decoy_noise"] = hash32_torch(seed ^ SALT_DECOY_NOISE, steps).double().div(4294967296.0).float()
        u = sum(hash32_torch(seed ^ SALT_DECOY_GAUSS, steps * 4 + i).double() / 4294967296.0 for i in range(4))
        g = (u - 2.0) / math.sqrt(4.0 / 12.0)
        out["decoy_gauss"] = (g / 3.0).clamp(-1, 1).float()
        out["decoy_episode"] = (hash32_torch(seed ^ SALT_DECOY_EPISODE, torch.zeros_like(steps)).double()
                                / 4294967296.0).float()

    return torch.stack([out[f] for f in names], 1)
