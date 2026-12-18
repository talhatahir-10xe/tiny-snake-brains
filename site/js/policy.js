// A tiny forward pass from exported JSON weights.
// Model JSON: {name, board_sizes, features, layers: [{W: [in][out], b: [out], activation}], param_count, ...}
// Tie rule (same as PyTorch argmax): the lowest action index wins (0 = left, 1 = straight, 2 = right).

export function logits(model, x) {
  let h = x;
  for (const layer of model.layers) {
    const out = layer.b.slice();
    for (let i = 0; i < h.length; i++) {
      const hi = h[i];
      if (hi === 0) continue;
      const row = layer.W[i];
      for (let j = 0; j < out.length; j++) out[j] += hi * row[j];
    }
    h = layer.activation === "tanh" ? out.map(Math.tanh) : out;
  }
  return h;
}

export function argmax(v) {
  let best = 0;
  for (let i = 1; i < v.length; i++) if (v[i] > v[best]) best = i;
  return best;
}

export function softmax(v) {
  const m = Math.max(...v);
  const e = v.map((x) => Math.exp(x - m));
  const s = e.reduce((a, b) => a + b, 0);
  return e.map((x) => x / s);
}
