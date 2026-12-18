"""The model ladder and a padded "population layout" for batched training.

Ladder:  linear (inputs -> 3 logits)  and  mlp_h{H} (inputs -> H tanh -> 3).
Optional per-input gate g_i = clamp(a_i, 0, 1) multiplies each input; a penalty
on sum(g) lets training switch inputs off (exact zeros are possible).

For speed, many runs (different input sets, hidden sizes, seeds) are trained
together. Every run is stored in one padded flat parameter vector of size D,
with a mask saying which entries are real. Masked entries never receive noise
or updates and are multiplied away in the forward pass, so a padded h8 model
behaves exactly like a real h8 model. Parameter counts use the real entries.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import torch

from .accel import Compiled
from .feature_spec import FEATURE_NAMES, resolve

LADDER = ["linear", "mlp_h2", "mlp_h4", "mlp_h8", "mlp_h16", "mlp_h32", "mlp_h64"]


def hidden_of(arch: str) -> int:
    return 0 if arch == "linear" else int(arch.split("_h")[1])


def param_count(arch: str, n_inputs: int) -> int:
    H = hidden_of(arch)
    if H == 0:
        return 3 * (n_inputs + 1)
    return n_inputs * H + H + H * 3 + 3


@dataclass
class RunSpec:
    """One training run inside a batched job."""
    name: str
    arch: str
    features: list
    seed: int = 0
    gated: bool = False
    gate_penalty: float = 0.0

    def __post_init__(self):
        self.features = resolve(self.features)

    @property
    def hidden(self):
        return hidden_of(self.arch)

    @property
    def params(self):
        return param_count(self.arch, len(self.features))


class Layout:
    """Offsets of every weight block inside the padded flat vector."""

    def __init__(self, union_features, h_max):
        self.features = list(union_features)
        self.I = I = len(self.features)
        self.H = H = max(h_max, 1)
        blocks = [("W1", (I, H)), ("b1", (H,)), ("W2", (H, 3)), ("b2", (3,)),
                  ("Wl", (I, 3)), ("bl", (3,)), ("gate", (I,))]
        self.slices, off = {}, 0
        for name, shape in blocks:
            n = 1
            for s in shape:
                n *= s
            self.slices[name] = (off, off + n, shape)
            off += n
        self.D = off

    def view(self, theta, name):
        a, b, shape = self.slices[name]
        return theta[..., a:b].reshape(*theta.shape[:-1], *shape)

    def masks(self, spec: RunSpec, device):
        """(param mask [D] bool, input mask [I], hidden mask [H], is_linear)."""
        I, H = self.I, self.H
        im = torch.tensor([f in spec.features for f in self.features], dtype=torch.bool, device=device)
        hm = torch.arange(H, device=device) < spec.hidden
        pm = torch.zeros(self.D, dtype=torch.bool, device=device)

        def setm(name, m):
            a, b, shape = self.slices[name]
            pm[a:b] = m.reshape(-1)

        lin = spec.hidden == 0
        if lin:
            setm("Wl", im[:, None].expand(I, 3))
            setm("bl", torch.ones(3, dtype=torch.bool, device=device))
        else:
            setm("W1", im[:, None] & hm[None, :])
            setm("b1", hm)
            setm("W2", hm[:, None].expand(H, 3))
            setm("b2", torch.ones(3, dtype=torch.bool, device=device))
        if spec.gated:
            setm("gate", im)
        return pm, im, hm, lin

    def init_theta(self, spec: RunSpec, gen: torch.Generator, device):
        theta = torch.zeros(self.D, device=device)
        pm, im, hm, lin = self.masks(spec, device)
        n_in = max(1, len(spec.features))
        w1 = torch.randn(self.I, self.H, generator=gen, device=device) / n_in ** 0.5
        a, b, _ = self.slices["W1"]
        theta[a:b] = w1.reshape(-1)
        a, b, _ = self.slices["gate"]
        theta[a:b] = 1.0
        return theta * pm + self._fixed_gate(spec, device, pm)

    def _fixed_gate(self, spec, device, pm):
        # Non-gated runs keep gate = 1 (masked out of training, so it's a constant).
        g = torch.zeros(self.D, device=device)
        a, b, _ = self.slices["gate"]
        if not spec.gated:
            g[a:b] = 1.0
        return g

    def forward(self, theta, x, imask, hmask, is_lin):
        """theta [M, D], x [M, K, I] -> logits [M, K, 3].
        imask [M, I], hmask [M, H], is_lin [M] (bool)."""
        v = [self.view(theta, k) for k in ("W1", "b1", "W2", "b2", "Wl", "bl", "gate")]
        return _pop_forward_c(theta.device, *v, x, imask, hmask, is_lin)


def _pop_forward(W1, b1, W2, b2, Wl, bl, gate, x, imask, hmask, is_lin):
    gate = gate.clamp(0, 1) * imask
    x = x * gate[:, None, :]
    h = torch.tanh(torch.baddbmm(b1[:, None, :], x, W1)) * hmask[:, None, :]
    mlp = torch.baddbmm(b2[:, None, :], h, W2)
    lin = torch.baddbmm(bl[:, None, :], x, Wl)
    return torch.where(is_lin[:, None, None], lin, mlp)


_pop_forward_c = Compiled(_pop_forward)


@dataclass
class TinyPolicy:
    """A compact, standalone trained model: what gets evaluated and exported."""
    name: str
    features: list
    layers: list  # [{"W": tensor [in, out], "b": tensor [out], "activation": "tanh"|"none"}]
    meta: dict = field(default_factory=dict)

    @property
    def param_count(self):
        return int(sum(l["W"].numel() + l["b"].numel() for l in self.layers))

    @property
    def weight_bytes(self):
        return 4 * self.param_count

    @property
    def arch(self):
        return "linear" if len(self.layers) == 1 else f"mlp_h{self.layers[0]['W'].shape[1]}"

    def to(self, device):
        return TinyPolicy(self.name, self.features,
                          [{"W": l["W"].to(device), "b": l["b"].to(device), "activation": l["activation"]}
                           for l in self.layers], self.meta)

    def logits(self, x):
        for l in self.layers:
            x = x @ l["W"].to(x) + l["b"].to(x)
            if l["activation"] == "tanh":
                x = torch.tanh(x)
        return x

    def to_dict(self):
        return {"name": self.name, "features": self.features,
                "layers": [{"W": l["W"].cpu(), "b": l["b"].cpu(), "activation": l["activation"]} for l in self.layers],
                "meta": self.meta}

    @classmethod
    def from_dict(cls, d):
        return cls(d["name"], d["features"], d["layers"], d.get("meta", {}))

    @classmethod
    def from_flat(cls, layout: Layout, theta, spec: RunSpec, gate_threshold=1e-6):
        """Extract the real (unpadded) network from a padded vector, folding gates
        into the first layer and dropping inputs whose gate is exactly 0."""
        theta = theta.detach().float().cpu()
        idx = [layout.features.index(f) for f in spec.features]
        gate = layout.view(theta, "gate").clamp(0, 1)[idx]
        keep = [i for i, g in enumerate(gate.tolist()) if g > gate_threshold] if spec.gated else list(range(len(idx)))
        feats = [spec.features[i] for i in keep]
        g = gate[keep][:, None]
        sel = torch.tensor([idx[i] for i in keep], dtype=torch.long)
        H = spec.hidden
        if H == 0:
            W = layout.view(theta, "Wl")[sel] * g
            layers = [{"W": W, "b": layout.view(theta, "bl").clone(), "activation": "none"}]
        else:
            W1 = layout.view(theta, "W1")[sel][:, :H] * g
            layers = [{"W": W1, "b": layout.view(theta, "b1")[:H].clone(), "activation": "tanh"},
                      {"W": layout.view(theta, "W2")[:H].clone(), "b": layout.view(theta, "b2").clone(), "activation": "none"}]
        return cls(spec.name, feats, layers, {"arch": spec.arch, "seed": spec.seed, "gated": spec.gated})
