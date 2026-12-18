// Deterministic 32-bit hash RNG, bit-identical to snakelab/rng.py.
// Every random choice in the game (food placement, decoys, seeds) goes through hash32.

export function hash32(seed, counter) {
  let x = (seed ^ Math.imul(counter, 0x9E3779B9)) >>> 0;
  x = (x ^ (x >>> 16)) >>> 0;
  x = Math.imul(x, 0x85EBCA6B) >>> 0;
  x = (x ^ (x >>> 13)) >>> 0;
  x = Math.imul(x, 0xC2B2AE35) >>> 0;
  x = (x ^ (x >>> 16)) >>> 0;
  return x;
}

export function episodeSeed(base, index) {
  return hash32((base ^ 0x5EED5EED) >>> 0, index);
}

const EVAL_BASE = 0xE7A1;

// The fixed evaluation games (odd seeds) used for every model in the study.
export function evalSeed(n, i) {
  return (episodeSeed(EVAL_BASE + n, i) | 1) >>> 0;
}

export const SALT_DECOY_NOISE = 0x0D0C0001;
export const SALT_DECOY_GAUSS = 0x0D0C0002;
export const SALT_DECOY_EPISODE = 0x0D0C0003;
