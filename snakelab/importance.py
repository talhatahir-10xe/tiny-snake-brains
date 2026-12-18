"""Which inputs matter? Scramble (permutation) importance, batched.

For a trained model we play B games per "block". Block 0 is the untouched model;
every other block shuffles one feature (or one group of features, jointly)
across the games of that block at every step, which destroys the information
in that input while keeping its distribution. All blocks play the *same* game
seeds, so the comparison is paired. Importance = drop in (fill + win rate).
"""
from __future__ import annotations

import torch

from .env_batched import BatchedSnake
from .evaluate import eval_seeds, rollout
from .feature_spec import GROUPS
from .features import compute_features


@torch.no_grad()
def scramble_importance(policy, n, device, games=500, seed=0, per_feature=True, per_group=True):
    policy = policy.to(device)
    feats = policy.features
    blocks = [("(none)", "none", [])]
    if per_feature:
        blocks += [(f, "feature", [f]) for f in feats]
    if per_group:
        for g, fs in GROUPS.items():
            fs = [f for f in fs if f in feats]
            if fs and (len(fs) > 1 or not per_feature):
                blocks.append((g, "group", fs))
    nb, I = len(blocks), len(feats)
    colmask = torch.zeros(nb, I, dtype=torch.bool, device=device)
    for b, (_, _, fs) in enumerate(blocks):
        for f in fs:
            colmask[b, feats.index(f)] = True
    seeds = eval_seeds(n, games) * nb
    env = BatchedSnake(n, seeds, device=device)
    B = env.B
    gen = torch.Generator(device=device).manual_seed(seed)
    rows = torch.arange(B, device=device)
    block_of = rows // games
    rowmask = colmask[block_of]                                   # [B, I]

    def act(env):
        x = compute_features(env, feats)
        perm = torch.rand(nb, games, device=device, generator=gen).argsort(1)
        src = (perm + torch.arange(nb, device=device)[:, None] * games).reshape(-1)
        S = torch.where(rowmask, src[:, None], rows[:, None])
        x = x.gather(0, S)
        return policy.logits(x).argmax(1)

    rollout(env, act)
    fill = (env.length.float() / n ** 2).view(nb, games).mean(1)
    win = env.won.float().view(nb, games).mean(1)
    score = fill + win
    out = []
    for b, (name, kind, fs) in enumerate(blocks):
        out.append({"name": name, "kind": kind, "n_cols": len(fs), "fill": fill[b].item(), "win": win[b].item(),
                    "score": score[b].item(), "drop_fill": (fill[0] - fill[b]).item(),
                    "drop_score": (score[0] - score[b]).item()})
    return out
