"""Does a model follow a fixed route? For every cell, how often does the snake leave it in its
most common direction (pooled over many games)? A Hamiltonian cycle scores 1.0; a player that
adapts its path to the food and its body scores lower. CPU-only, small, safe to run beside training."""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from snakelab.env_batched import BatchedSnake  # noqa: E402
from snakelab.evaluate import eval_seeds, make_policy_fn  # noqa: E402
from snakelab.runner import load_policy  # noqa: E402

torch.set_num_threads(1)
N, GAMES = 6, 200
MODELS = [("nosearch_long_n6", "NO_SEARCH-long_linear_s0", "no flood fills, linear (150 params)"),
          ("nosearch_long_n6", "NO_SEARCH-long_mlp_h16_s2", "no flood fills, h16 (851 params)"),
          ("map_n6_search", "ladder10_mlp_h2_s1", "flood fills, h2 (31 params)"),
          ("map_n6_search", "ladder10_linear_s1", "flood fills, linear (33 params)"),
          ("core_n6", "ALL_linear_s1", "all 55 inputs, linear (168 params)")]


def consistency(job, run):
    pol = load_policy(job, run)
    env = BatchedSnake(N, eval_seeds(N, GAMES), device="cpu")
    act = make_policy_fn(pol)
    moves = defaultdict(Counter)
    late = defaultdict(Counter)   # only once the snake is at least half the board long
    with torch.no_grad():
        for _ in range(4 * N ** 3):
            live = ~env.done
            if not live.any():
                break
            r, c, ln = env.head_r.clone(), env.head_c.clone(), env.length.clone()
            env.step(act(env))
            for i in torch.nonzero(live).flatten().tolist():
                key = (int(r[i]), int(c[i]))
                moves[key][int(env.heading[i])] += 1
                if int(ln[i]) >= N * N // 2:
                    late[key][int(env.heading[i])] += 1

    def score(m):
        tot = sum(sum(v.values()) for v in m.values())
        return sum(max(v.values()) for v in m.values()) / max(tot, 1)
    return score(moves), score(late), float(env.won.float().mean())


out = {}
for job, run, label in MODELS:
    try:
        a, b, w = consistency(job, run)
    except Exception as e:  # missing model etc.
        print(label, "skipped:", e)
        continue
    out[label] = {"all_steps": a, "second_half": b, "win_rate": w}
    print(f"{label:40s} same move per cell: all steps {a:.3f}, long snake {b:.3f}  (wins {w:.2f})")
(ROOT / "results" / "route_consistency_n6.json").write_text(json.dumps(out, indent=1))
