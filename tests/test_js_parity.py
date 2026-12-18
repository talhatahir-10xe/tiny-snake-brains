"""The website's JavaScript must play exactly the same games as Python (needs Node)."""
import json
import shutil
import subprocess
from pathlib import Path

import pytest
import torch

from snakelab.export import export_models
from snakelab.feature_spec import FEATURE_NAMES, NAMED_SETS
from snakelab.models import TinyPolicy
from snakelab.rng import TEST_VECTORS
from snakelab.evaluate import eval_seeds

ROOT = Path(__file__).resolve().parent.parent


def random_policy(name, feats, H, seed):
    g = torch.Generator().manual_seed(seed)
    if H == 0:
        layers = [{"W": torch.randn(len(feats), 3, generator=g), "b": torch.randn(3, generator=g), "activation": "none"}]
    else:
        layers = [{"W": torch.randn(len(feats), H, generator=g), "b": torch.randn(H, generator=g), "activation": "tanh"},
                  {"W": torch.randn(H, 3, generator=g), "b": torch.randn(3, generator=g), "activation": "none"}]
    return TinyPolicy(name, list(feats), layers)


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_js_parity(tmp_path):
    entries = [(random_policy("all_h8", FEATURE_NAMES, 8, 0), [6], "t", {}),
               (random_policy("classic_lin", NAMED_SETS["CLASSIC"], 0, 1), [8], "t", {}),
               (random_policy("nosearch_h4", NAMED_SETS["NO_SEARCH"], 4, 2), [10], "t", {})]
    out = tmp_path / "models"
    export_models(entries, out, out / "test_vectors.json")
    rv = {"hash": [list(t) for t in TEST_VECTORS],
          "eval_seeds": [[n, i, s] for n in (6, 8) for i, s in enumerate(eval_seeds(n, 5))]}
    (out / "rng_vectors.json").write_text(json.dumps(rv))
    r = subprocess.run(["node", str(ROOT / "site/js/test_parity.mjs"), str(tmp_path)], capture_output=True, text=True)
    print(r.stdout, r.stderr)
    assert r.returncode == 0, r.stdout + r.stderr
