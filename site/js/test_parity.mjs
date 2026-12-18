// Node parity test: the website's JS must reproduce the Python games exactly.
// Usage: node site/js/test_parity.mjs   (run from the repo root)
import { readFileSync } from "node:fs";
import { pathToFileURL } from "node:url";
import { hash32, evalSeed } from "./rng.js";
import { Game } from "./game.js";
import { featureVector } from "./features.js";
import { logits, argmax } from "./policy.js";

// Optional argument: a folder holding models/ (default: the site folder).
const root = process.argv[2] ? pathToFileURL(process.argv[2].replace(/\/?$/, "/")) : new URL("../", import.meta.url);
const read = (p) => JSON.parse(readFileSync(new URL(p, root), "utf8"));
let failures = 0, checks = 0;
const fail = (msg) => { failures++; if (failures < 20) console.error("FAIL", msg); };

// 1) hash vectors (from snakelab/rng.py TEST_VECTORS, exported to rng_vectors.json)
const hv = read("models/rng_vectors.json");
for (const [s, c, h] of hv.hash) { checks++; if (hash32(s, c) !== h) fail(`hash32(${s},${c})=${hash32(s, c)} != ${h}`); }
for (const [n, i, s] of hv.eval_seeds) { checks++; if (evalSeed(n, i) !== s) fail(`evalSeed(${n},${i})`); }

// 2) game + features + policy replay
const vectors = read("models/test_vectors.json");
const index = read("models/index.json");
for (const entry of index) {
  const model = read("models/" + entry.file);
  for (const rec of vectors[entry.name] || []) {
    const g = new Game(rec.n, rec.seed);
    rec.steps.forEach((st, t) => {
      checks++;
      if (g.food !== st.food || g.length !== st.length) fail(`${entry.name} seed ${rec.seed} t=${t}: state differs`);
      const x = featureVector(g, model.features);
      x.forEach((v, j) => { if (Math.abs(v - st.x[j]) > 1e-6) fail(`${entry.name} t=${t} feature ${model.features[j]}: ${v} vs ${st.x[j]}`); });
      const lg = logits(model, x);
      lg.forEach((v, j) => { if (Math.abs(v - st.logits[j]) > 1e-4) fail(`${entry.name} t=${t} logit ${j}: ${v} vs ${st.logits[j]}`); });
      const a = argmax(lg);
      if (a !== st.action && !st.near_tie) fail(`${entry.name} t=${t}: action ${a} vs ${st.action}`);
      g.step(st.action);
    });
    checks++;
    if (g.length !== rec.final.length || g.won !== rec.final.won) fail(`${entry.name} seed ${rec.seed}: final state differs`);
  }
}
console.log(failures === 0 ? `JS parity OK (${checks} checks)` : `JS parity FAILED: ${failures} of ${checks} checks`);
process.exit(failures === 0 ? 0 : 1);
