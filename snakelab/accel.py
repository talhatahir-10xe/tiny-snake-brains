"""Optional torch.compile acceleration, with an eager fallback.

The arena is launch-bound: one game step is ~60 tiny GPU kernels, each doing
almost no work, so the GPU spends most of its time waiting for Python. Inductor
fuses those into a handful of kernels (7-9x faster per step on an RTX 2070).

Set SNAKE_COMPILE=0 to force eager mode. Compilation only applies to CUDA.
"""
from __future__ import annotations

import os

import torch

_ENABLED = os.environ.get("SNAKE_COMPILE", "1") == "1"
_FAILED = set()

try:
    import torch._dynamo
    torch._dynamo.config.cache_size_limit = 128
    torch._dynamo.config.accumulated_cache_size_limit = 1024
except Exception:  # pragma: no cover
    _ENABLED = False


def enabled(device) -> bool:
    return _ENABLED and torch.device(device).type == "cuda"


def set_enabled(flag: bool):
    global _ENABLED
    _ENABLED = flag


class Compiled:
    """Wrap ``fn``; use a compiled version on CUDA, fall back to eager on any error."""

    def __init__(self, fn):
        self.fn = fn
        self.cfn = None

    def __call__(self, device, *args, **kwargs):
        if enabled(device) and self.fn not in _FAILED:
            if self.cfn is None:
                self.cfn = torch.compile(self.fn, dynamic=False)
            try:
                return self.cfn(*args, **kwargs)
            except Exception as e:  # pragma: no cover
                print(f"[accel] torch.compile failed for {self.fn.__name__} ({type(e).__name__}: {e}); using eager.",
                      flush=True)
                _FAILED.add(self.fn)
        return self.fn(*args, **kwargs)
