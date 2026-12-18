"""Export trained models to small JSON files for the website, plus parity test vectors.

Test vectors: Python plays a few games with the model (reference env). For each
step we store the food, length, features, logits and chosen action. The Node
script site/js/test_parity.mjs replays the same seeds and actions and checks
it gets identical games, features (1e-6), logits (1e-4) and actions.
"""
from __future__ import annotations

import json
from pathlib import Path

import torch

from .env_reference import SnakeGame
from .evaluate import eval_seeds
from .features_reference import features as ref_features
from .models import TinyPolicy


def _r(x, d=7):
    return [round(float(v), d) for v in x]


def policy_json(pol: TinyPolicy, board_sizes, label=None, extra=None):
    d = {
        "name": pol.name,
        "label": label or pol.name,
        "board_sizes": list(board_sizes),
        "features": list(pol.features),
        "arch": pol.arch,
        "layers": [{"W": [_r(row) for row in l["W"].tolist()], "b": _r(l["b"].tolist()),
                    "activation": l["activation"]} for l in pol.layers],
        "param_count": pol.param_count,
        "weight_bytes": pol.weight_bytes,
        "metrics": pol.meta.get("eval", {}),
    }
    d.update(extra or {})
    return d


def rounded_policy(d):
    """The policy exactly as the website sees it (weights rounded to 7 decimals)."""
    layers = [{"W": torch.tensor(l["W"], dtype=torch.float64), "b": torch.tensor(l["b"], dtype=torch.float64),
               "activation": l["activation"]} for l in d["layers"]]
    return TinyPolicy(d["name"], d["features"], layers)


def test_vectors(d, n, games=3, max_steps=400):
    pol = rounded_policy(d)
    out = []
    for i in range(games):
        seed = eval_seeds(n, games)[i]
        g = SnakeGame(n, seed)
        rec = {"n": n, "seed": seed, "steps": []}
        while not g.done and len(rec["steps"]) < max_steps:
            x = torch.tensor(ref_features(g, d["features"]), dtype=torch.float64)
            lg = pol.logits(x[None])[0]
            a = int(lg.argmax())
            srt = sorted(lg.tolist(), reverse=True)
            rec["steps"].append({"food": g.food, "length": g.length, "x": _r(x.tolist(), 9),
                                 "logits": _r(lg.tolist(), 6), "action": a,
                                 "near_tie": (srt[0] - srt[1]) < 1e-4})
            g.step(a)
        rec["final"] = {"length": g.length, "won": g.won, "death": g.death, "steps": g.steps}
        out.append(rec)
    return out


def export_models(entries, out_dir, vectors_path):
    """entries: list of (TinyPolicy, board_sizes, label, extra). Writes models + index + vectors."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    index, vectors = [], {}
    for pol, sizes, label, extra in entries:
        d = policy_json(pol, sizes, label, extra)
        fname = f"{pol.name}.json"
        (out_dir / fname).write_text(json.dumps(d, separators=(",", ":")))
        index.append({"file": fname, "name": pol.name, "label": d["label"], "board_sizes": d["board_sizes"],
                      "param_count": d["param_count"], "weight_bytes": d["weight_bytes"],
                      "n_inputs": len(d["features"]), "metrics": d["metrics"], **(extra or {})})
        vectors[pol.name] = test_vectors(d, sizes[0])
    (out_dir / "index.json").write_text(json.dumps(index, indent=1))
    Path(vectors_path).write_text(json.dumps(vectors, separators=(",", ":")))
    return index
