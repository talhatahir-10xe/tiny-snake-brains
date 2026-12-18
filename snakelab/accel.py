"""Optional torch.compile acceleration, with an eager fallback.

The arena is launch-bound: one game step is ~60 tiny GPU kernels, each doing
almost no work, so the GPU spends most of its time waiting for Python. Inductor
fuses those into a handful of kernels (7-9x faster per step on an RTX 2070).

Set SNAKE_COMPILE=0 to force eager mode. Compilation only applies to CUDA.
"""
from __future__ import annotations

import ctypes
import glob
import os


def _blocking_sync():
    """Make the CPU sleep (instead of busy-spinning at 100%) while it waits for the
    GPU. Measured on this laptop: CPU use during GPU waits drops from 100% of a
    core to ~3%, for ~3% lower speed. Must run before CUDA is initialised."""
    if os.environ.get("SNAKE_BLOCKING_SYNC", "1") != "1":
        return False
    try:
        import torch as _t
        base = os.path.dirname(os.path.dirname(_t.__file__))
        libs = glob.glob(os.path.join(base, "nvidia", "cuda_runtime", "lib", "libcudart.so*"))
        if not libs or _t.cuda.is_initialized():
            return False
        rt = ctypes.CDLL(libs[0])
        return rt.cudaSetDeviceFlags(ctypes.c_uint(4)) == 0  # cudaDeviceScheduleBlockingSync
    except Exception:
        return False


BLOCKING_SYNC = _blocking_sync()

import torch  # noqa: E402

_ENABLED = os.environ.get("SNAKE_COMPILE", "1") == "1"
_FAILED = set()

# Keep the CPU cool: by default Inductor compiles kernels on every core at once,
# which pushed this laptop's CPU to 97 C. One compile worker is slower to start
# but gentle, and compiled kernels are cached on disk for later runs.
os.environ.setdefault("TORCHINDUCTOR_COMPILE_THREADS", "1")
torch.set_num_threads(int(os.environ.get("SNAKE_CPU_THREADS", "2")))

try:
    import torch._inductor.config as _ic
    _ic.compile_threads = int(os.environ["TORCHINDUCTOR_COMPILE_THREADS"])
    _ic.fx_graph_cache = True
except Exception:  # pragma: no cover
    pass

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
                self.cfn = torch.compile(self.fn, dynamic=None)  # static first, then one dynamic-batch recompile
            try:
                return self.cfn(*args, **kwargs)
            except Exception as e:  # pragma: no cover
                print(f"[accel] torch.compile failed for {self.fn.__name__} ({type(e).__name__}: {e}); using eager.",
                      flush=True)
                _FAILED.add(self.fn)
        return self.fn(*args, **kwargs)
