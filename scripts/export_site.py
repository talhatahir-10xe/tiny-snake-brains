"""Pick models from results/runs.csv and export them (plus parity vectors) to site/models/.

Picks per board size: the smallest model that meets the best mastery level any
model reached, the classic 6-input model, and the big reference model.
Then run:  node site/js/test_parity.mjs
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import pandas as pd

from snakelab.export import export_models
from snakelab.rng import TEST_VECTORS
from snakelab.evaluate import eval_seeds
from snakelab.runner import load_policy

LEVELS = [("win_rate", 0.9, "wins 90%+ of games"), ("mean_fill", 0.9, "fills 90%+ on average"),
          ("mean_fill", 0.75, "fills 75%+ on average"), ("mean_fill", 0.5, "fills half the board on average")]


def pick(df, n):
    d = df[(df.board == n) & (df.method == "es")]
    picks = []
    for col, thr, desc in LEVELS:
        ok = d[d[col] >= thr]
        if len(ok):
            r = ok.assign(s=-(ok.mean_fill + ok.win_rate)).sort_values(["params", "n_inputs", "s"]).iloc[0]
            picks.append((r, f"Smallest that {desc} on {n}×{n}", "smallest"))
            break
    ns = d[d.max_tier <= 1]  # no flood-fill inputs: the network has to do its own planning
    for col, thr, desc in LEVELS:
        ok = ns[ns[col] >= thr]
        if len(ok):
            r = ok.assign(s=-(ok.mean_fill + ok.win_rate)).sort_values(["params", "n_inputs", "s"]).iloc[0]
            picks.append((r, f"Smallest that {desc} with no flood-fill inputs on {n}×{n}", "nosearch"))
            break
    classic = d[d.run.str.startswith("CLASSIC_")]
    if len(classic):
        r = classic.assign(s=classic.mean_fill + classic.win_rate).sort_values("s").iloc[-1]
        picks.append((r, f"Classic 6 inputs on {n}×{n}", "classic"))
    ref = d[d.run.str.startswith("ALL_mlp_h64")]
    if len(ref):
        r = ref.assign(s=ref.mean_fill + ref.win_rate).sort_values("s").iloc[-1]
        picks.append((r, f"Big reference (all 55 inputs) on {n}×{n}", "reference"))
    return picks


def main():
    from snakelab.runner import RESULTS
    df = pd.read_csv(RESULTS / "runs.csv")
    entries, seen = [], set()
    for n in sorted(df.board.unique()):
        for r, label, kind in pick(df, n):
            pol = load_policy(r.job_id, r.run)
            pol.name = f"n{n}_{kind}_{r.run}"
            if pol.name in seen:
                continue
            seen.add(pol.name)
            pol.meta["eval"] = {k: float(r[k]) for k in ["win_rate", "mean_fill", "steps_per_food", "median_length"]}
            label = f"{label} · {pol.param_count} params · {len(pol.features)} inputs"
            entries.append((pol, [int(n)], label, {"kind": kind}))
    out = ROOT / "site" / "models"
    export_models(entries, out, out / "test_vectors.json")
    rv = {"hash": [list(t) for t in TEST_VECTORS],
          "eval_seeds": [[n, i, s] for n in (6, 8, 10, 12) for i, s in enumerate(eval_seeds(n, 5))]}
    (out / "rng_vectors.json").write_text(json.dumps(rv))
    for pol, sizes, label, _ in entries:
        print(f"exported {pol.name}: {label}")


if __name__ == "__main__":
    main()
    import build_site_bundle   # keep site/js/bundle.js (the offline build) in step with the models
    build_site_bundle.main()
