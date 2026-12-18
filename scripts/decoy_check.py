"""Ablate-to-constant check for the decoy inputs (and the weight-norm comparison).

A shuffle test can't tell whether a model uses *randomness* from an input (a shuffled
noise column is still noise). Fixing the input to its mean removes that too.
Runs on CPU (small), so it can run next to GPU training:
    SNAKE_COMPILE=0 CUDA_VISIBLE_DEVICES= python3 scripts/decoy_check.py core_n6 6
"""
import json
import sys

import pandas as pd
import torch

from snakelab.evaluate import evaluate_policy
from snakelab.feature_spec import GROUP_OF
from snakelab.runner import RESULTS, load_policy

MEANS = {"decoy_noise": 0.5, "decoy_gauss": 0.0, "decoy_episode": 0.5}
job, n = sys.argv[1], int(sys.argv[2])
games = 500
runs = json.loads((RESULTS / "jobs" / f"{job}.json").read_text())["runs"]
rows = []
for run, info in runs.items():
    p = load_policy(job, run)
    dec = [f for f in p.features if GROUP_OF[f] == "decoy"]
    if not dec:
        continue
    norm = p.layers[0]["W"].float().norm(dim=1)  # W is [inputs, outputs]
    rank = {p.features[i]: r for r, i in enumerate(norm.argsort(descending=True).tolist())}
    base, _ = evaluate_policy(p, n, "cpu", count=games)
    for d in dec:
        m, _ = evaluate_policy(p, n, "cpu", count=games, fix={d: MEANS[d]})
        rows.append({"board": n, "run": run, "params": p.param_count, "inputs": len(p.features), "decoy": d,
                     "weight_rank": rank[d], "weight_norm": round(norm[p.features.index(d)].item(), 3),
                     "median_weight_norm": round(norm.median().item(), 3),
                     "fill": base["mean_fill"], "fill_const": m["mean_fill"],
                     "win": base["win_rate"], "win_const": m["win_rate"],
                     "drop_fill": base["mean_fill"] - m["mean_fill"]})
    print(run, flush=True)
df = pd.DataFrame(rows)
out = RESULTS / f"decoy_constant_n{n}.csv"
df.to_csv(out, index=False)
print(df.round(3).to_string(index=False))
print("max |drop in fill| when a decoy is fixed:", df.drop_fill.abs().max().round(4), "->", out)
