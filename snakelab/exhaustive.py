"""Exhaustive search over every possible policy for tiny binary input sets.

With k binary inputs a policy is just a lookup table: 2**k situations, 3 actions each,
so there are 3**(2**k) policies (k=1: 9, k=2: 81, k=3: 6,561). That is small enough to
play *every one of them* at once on the GPU. The result is the true optimum for those
inputs, which separates "the information isn't there" from "training couldn't find it".

Selection uses training seeds (even); the best tables are then re-scored on the usual
1,000 evaluation seeds (odd), like every other model in the study.
"""
from __future__ import annotations

import itertools

import torch

from .env_batched import BatchedSnake
from .evaluate import eval_seeds, metrics, rollout, train_seeds_tensor
from .features import compute_features

TRAIN_BASE = 0xE5A0


def all_tables(k, device):
    """[3**(2**k), 2**k] int64: every action table over 2**k situations."""
    S = 2 ** k
    P = 3 ** S
    idx = torch.arange(P, device=device, dtype=torch.int64)
    pw = 3 ** torch.arange(S, device=device, dtype=torch.int64)
    return (idx[:, None] // pw[None, :]) % 3


def _codes(env, names):
    x = compute_features(env, names)
    if not bool(((x == 0) | (x == 1)).all()):
        raise ValueError(f"inputs {names} are not binary; exhaustive search needs binary inputs")
    w = 2 ** torch.arange(len(names), device=x.device, dtype=torch.int64)
    return (x.round().long() * w).sum(1)


@torch.no_grad()
def play_tables(n, names, tables, seeds, device, chunk_games=16384):
    """Play every table on the same games. Returns per-table (mean fill, win rate) on ``seeds``."""
    P, G = tables.shape[0], seeds.numel()
    per = max(1, chunk_games // G)
    fill = torch.empty(P, device=device)
    win = torch.empty(P, device=device)
    for p0 in range(0, P, per):
        p1 = min(P, p0 + per)
        env = BatchedSnake(n, seeds.repeat(p1 - p0), device=device)
        tab = tables[p0:p1].repeat_interleave(G, dim=0)  # [B, S]
        rows = torch.arange(env.B, device=device)

        def act(e):
            return tab[rows, _codes(e, names)]

        rollout(env, act)
        L = env.length.float().view(p1 - p0, G)
        fill[p0:p1] = (L / (n * n)).mean(1)
        win[p0:p1] = env.won.float().view(p1 - p0, G).mean(1)
    return fill, win


@torch.no_grad()
def exhaustive(n, names, device, train_games=32, top=8, eval_games=1000):
    """Best lookup-table policies for binary inputs ``names``. Returns a list of dicts, best first."""
    k = len(names)
    tables = all_tables(k, device)
    seeds = train_seeds_tensor(TRAIN_BASE + n, 0, train_games, device)
    fill, win = play_tables(n, names, tables, seeds, device)
    score = fill + win
    order = torch.argsort(score, descending=True)[:top]
    ev_seeds = torch.as_tensor(eval_seeds(n, eval_games), device=device)
    best = tables[order]
    efill, ewin = play_tables(n, names, best, ev_seeds, device)
    out = []
    for i, p in enumerate(order.tolist()):
        out.append({"inputs": names, "k": k, "policies_tried": int(tables.shape[0]), "table_index": p,
                    "table": best[i].tolist(), "train_fill": fill[p].item(), "train_win": win[p].item(),
                    "eval_fill": efill[i].item(), "eval_win": ewin[i].item()})
    out.sort(key=lambda r: -(r["eval_fill"] + r["eval_win"]))
    return out


def describe(names, table, plain):
    """Readable rules for a table: one line per situation."""
    acts = ["turn left", "go straight", "turn right"]
    lines = []
    for code, bits in enumerate(itertools.product([0, 1], repeat=len(names))):
        bits = bits[::-1]  # code = sum(bit_j * 2**j)
        cond = " and ".join(f"{plain.get(f, f)}={b}" for f, b in zip(names, bits))
        lines.append(f"if {cond}: {acts[table[code]]}")
    return lines


@torch.no_grad()
def best_subsets(n, pool, k, device, train_games=32, keep_global=20, eval_games=1000, log=print, stop=None):
    """Every k-subset of the binary inputs in ``pool`` x every lookup table over it.

    Screening plays all of them on ``train_games`` training seeds; the global top
    ``keep_global`` (subset, table) pairs are then re-scored on the evaluation seeds.
    Returns (per-subset best rows, final top list)."""
    tables = all_tables(k, device)
    seeds = train_seeds_tensor(TRAIN_BASE + n, 0, train_games, device)
    per_subset, cands = [], []
    for names in itertools.combinations(pool, k):
        if stop is not None and stop():
            break
        names = list(names)
        fill, win = play_tables(n, names, tables, seeds, device)
        score = fill + win
        top = torch.argsort(score, descending=True)[:3].tolist()
        per_subset.append({"inputs": "|".join(names), "train_fill": fill[top[0]].item(),
                           "train_win": win[top[0]].item(), "table": "".join(map(str, tables[top[0]].tolist()))})
        cands += [(score[p].item(), names, p) for p in top]
    cands.sort(key=lambda c: -c[0])
    final = []
    ev = torch.as_tensor(eval_seeds(n, eval_games), device=device)
    for sc, names, p in cands[:keep_global]:
        efill, ewin = play_tables(n, names, tables[p:p + 1], ev, device)
        final.append({"inputs": names, "table": tables[p].tolist(), "train_score": sc,
                      "eval_fill": efill.item(), "eval_win": ewin.item()})
    final.sort(key=lambda r: -(r["eval_fill"] + r["eval_win"]))
    return per_subset, final
