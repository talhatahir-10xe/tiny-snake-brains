"""The padded batched network (used in training) must equal the compact exported one."""
import pytest
import torch

from snakelab.feature_spec import FEATURE_NAMES, NAMED_SETS
from snakelab.models import Layout, RunSpec, TinyPolicy, param_count


@pytest.mark.parametrize("spec", [
    RunSpec("lin", "linear", "CLASSIC"),
    RunSpec("h8", "mlp_h8", "NO_VIEW"),
    RunSpec("h64", "mlp_h64", "ALL"),
    RunSpec("g", "mlp_h16", "ALL", gated=True, gate_penalty=0.3),
])
def test_padded_equals_compact(spec):
    union = FEATURE_NAMES
    L = Layout(union, 64)
    g = torch.Generator().manual_seed(0)
    pm, im, hm, lin = L.masks(spec, "cpu")
    theta = torch.randn(L.D, generator=g) * pm.float()
    a, b, _ = L.slices["gate"]
    if spec.gated:  # some gates exactly closed, some partly open
        theta[a:b] = torch.rand(b - a, generator=g) * 1.6 - 0.4
        theta[a:b] *= im.float()
    else:
        theta[a:b] = 1.0
    x = torch.rand(1, 200, L.I, generator=g)
    padded = L.forward(theta[None], x, im.float()[None], hm.float()[None], torch.tensor([lin]))[0]
    pol = TinyPolicy.from_flat(L, theta, spec)
    xs = x[0][:, [L.features.index(f) for f in pol.features]]
    compact = pol.logits(xs)
    assert torch.allclose(padded, compact, atol=1e-5)
    if not spec.gated:
        assert pol.param_count == param_count(spec.arch, len(spec.features))
    else:
        assert len(pol.features) <= len(spec.features)


def test_param_counts():
    assert param_count("mlp_h64", 55) == 3779
    assert param_count("linear", 6) == 21
