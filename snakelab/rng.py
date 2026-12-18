"""Deterministic 32-bit hash RNG shared by Python, PyTorch and JavaScript.

Every random choice in the game (food placement, decoy inputs, episode seeds)
goes through ``hash32(seed, counter)``. The same function exists in
``site/js/rng.js`` and produces bit-identical results, which is what lets a
game started with seed S look the same in all three implementations.

The mix is a "murmur3 finalizer" applied to ``seed ^ (counter * golden)``.
All arithmetic is mod 2**32.
"""
from __future__ import annotations

M32 = 0xFFFFFFFF
GOLDEN = 0x9E3779B9
C1 = 0x85EBCA6B
C2 = 0xC2B2AE35


def hash32(seed: int, counter: int) -> int:
    """Mix (seed, counter) into a well-scrambled uint32."""
    x = (seed ^ ((counter * GOLDEN) & M32)) & M32
    x ^= x >> 16
    x = (x * C1) & M32
    x ^= x >> 13
    x = (x * C2) & M32
    x ^= x >> 16
    return x


def hash32_torch(seed, counter):
    """Same as :func:`hash32` on int64 tensors (values in [0, 2**32)).

    Multiplying two uint32 values can overflow int64; torch wraps around
    (two's complement), and the low 32 bits stay correct, so masking with
    ``& M32`` gives the exact uint32 result. Shifts happen only on masked,
    non-negative values, so arithmetic vs logical shift doesn't matter.
    """
    x = (seed ^ ((counter * GOLDEN) & M32)) & M32
    x = x ^ (x >> 16)
    x = (x * C1) & M32
    x = x ^ (x >> 13)
    x = (x * C2) & M32
    x = x ^ (x >> 16)
    return x


def uniform(seed: int, counter: int) -> float:
    """A float in [0, 1) from the hash."""
    return hash32(seed, counter) / 4294967296.0


# Salts that separate independent random streams derived from one game seed.
SALT_DECOY_NOISE = 0x0D0C0001
SALT_DECOY_GAUSS = 0x0D0C0002
SALT_DECOY_EPISODE = 0x0D0C0003


def episode_seed(base_seed: int, index: int) -> int:
    """Seed of the ``index``-th game in a seed schedule."""
    return hash32(base_seed ^ 0x5EED5EED, index)


# Test vectors shared with site/js/rng.js (checked in tests and in Node).
TEST_VECTORS = [(s, c, hash32(s, c)) for s, c in [
    (0, 0), (1, 0), (0, 1), (12345, 67), (0xFFFFFFFF, 0xFFFFFFFF),
    (0xDEADBEEF, 3), (42, 1000), (7, 123456789),
]]
