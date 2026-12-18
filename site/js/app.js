// Human vs. tiny AI: two boards, same seed, live brain view.
import { Game, hamiltonianTable } from "./game.js";
import { featureVector, PLAIN } from "./features.js";
import { logits, argmax, softmax } from "./policy.js";
import { evalSeed } from "./rng.js";

const $ = (id) => document.getElementById(id);
const store = {
  get(k, d) { try { const v = localStorage.getItem(k); return v === null ? d : JSON.parse(v); } catch { return d; } },
  set(k, v) { try { localStorage.setItem(k, JSON.stringify(v)); } catch { /* private mode: fine */ } },
};

const AI_SPEEDS = [null, 100, 60, 30, 10]; // ms per AI step; null = same as you
const AI_SPEED_LABELS = ["same as you", "quick", "fast", "very fast", "blur"];
const KEYS = { ArrowUp: 0, KeyW: 0, ArrowRight: 1, KeyD: 1, ArrowDown: 2, KeyS: 2, ArrowLeft: 3, KeyA: 3 };

let models = [];
let model = null;          // selected entry (with .data loaded) or {hamiltonian: true}
let n = 8, seed = 0;
let you, ai, queuedDir = null, running = false, paused = false, finished = false;
let tYou = 0, tAi = 0, lastT = 0;
let lastProbs = [1 / 3, 1 / 3, 1 / 3], lastX = [], lastAction = 1;
let studyIndex = 0;
let watch = false;          // AI plays alone (button or ?watch=1)
const params = new URLSearchParams(location.search);

// ---------------------------------------------------------------------------
async function loadModels() {
  try {
    const idx = await (await fetch("models/index.json")).json();
    models = idx;
  } catch { models = []; }
  models.push({ name: "hamiltonian", label: "Hamiltonian cycle (hand-written, never loses)", hamiltonian: true,
                board_sizes: [6, 8, 10, 12], param_count: 0, weight_bytes: 0 });
  const sel = $("model");
  sel.innerHTML = "";
  models.forEach((m, i) => {
    const o = document.createElement("option");
    o.value = i;
    o.textContent = m.hamiltonian ? m.label : `${m.label}`;
    sel.appendChild(o);
  });
  const saved = store.get("tsb.model", 0);
  const byName = models.findIndex((m) => m.name === params.get("model"));
  sel.value = byName >= 0 ? byName : saved < models.length ? saved : 0;
  if (params.get("n") && models[+sel.value].board_sizes.includes(+params.get("n"))) n = +params.get("n");
  if (params.get("seed")) seed = +params.get("seed") >>> 0;
  await selectModel();
  if (params.get("aispeed")) { $("aispeed").value = params.get("aispeed"); $("aispeed").dispatchEvent(new Event("input")); }
  if (params.get("watch")) watchAI();
}

async function selectModel() {
  const m = models[+$("model").value];
  if (!m.hamiltonian && !m.data) m.data = await (await fetch("models/" + m.file)).json();
  model = m;
  store.set("tsb.model", +$("model").value);
  const bsel = $("board");
  const prev = +bsel.value || n;
  bsel.innerHTML = "";
  for (const s of m.board_sizes) {
    const o = document.createElement("option");
    o.value = s; o.textContent = `${s} × ${s}`;
    bsel.appendChild(o);
  }
  bsel.value = m.board_sizes.includes(prev) ? prev : m.board_sizes[0];
  n = +bsel.value;
  describeModel();
  newGame(true);
}

function describeModel() {
  if (model.hamiltonian) {
    $("modelinfo").textContent = "A fixed route that visits every cell in a loop. It always wins, but slowly. No learning, no inputs.";
    return;
  }
  const d = model.data;
  const kb = d.weight_bytes >= 1024 ? `${(d.weight_bytes / 1024).toFixed(1)} KB` : `${d.weight_bytes} bytes`;
  const m = model.metrics || {};
  const perf = m.mean_fill !== undefined ? ` On the study's 1,000 test games it filled ${(100 * m.mean_fill).toFixed(0)}% of the board on average and won ${(100 * m.win_rate).toFixed(0)}% of games.` : "";
  $("modelinfo").innerHTML = `<strong>${d.param_count} parameters</strong> (${kb} of weights), ${d.features.length} inputs, ${d.arch === "linear" ? "no hidden layer" : d.layers[0].b.length + " hidden neurons"}.${perf}`;
}

// ---------------------------------------------------------------------------
function newGame(keepSeed = false) {
  if (!keepSeed || !seed) seed = (Math.random() * 2 ** 32) >>> 0;
  if ($("study").checked) {
    seed = evalSeed(n, studyIndex);
    $("study-progress").textContent = `game ${studyIndex + 1} of 10 on ${n} × ${n}`;
  }
  you = new Game(n, seed);
  ai = new Game(n, seed);
  $("seed").textContent = seed;
  queuedDir = null; running = false; paused = false; finished = false; watch = false;
  $("you").closest(".card").classList.remove("idle");
  tYou = tAi = 0;
  $("summary").hidden = true;
  setStatus("Press an arrow key, WASD, or swipe on your board to start. Space pauses.");
  thinkAI();
  drawAll();
}

function setStatus(t) { $("status").textContent = t; }

function aiAction() {
  if (model.hamiltonian) {
    if (!model.table || model.tableN !== n) { model.table = hamiltonianTable(n); model.tableN = n; }
    const d = model.table[ai.headR * n + ai.headC];
    const a = (d - ai.heading + 1 + 4) % 4;
    lastProbs = [a === 0 ? 1 : 0, a === 1 ? 1 : 0, a === 2 ? 1 : 0];
    lastX = [];
    return a;
  }
  return lastAction;
}

function thinkAI() {
  if (model.hamiltonian) { aiAction(); renderBrain(); return; }
  const d = model.data;
  lastX = featureVector(ai, d.features);
  const lg = logits(d, lastX);
  lastProbs = softmax(lg);
  lastAction = argmax(lg);
  renderBrain();
}

// ---------------------------------------------------------------------------
function tick(now) {
  const dt = Math.min(now - lastT, 250);
  lastT = now;
  if (running && !paused && !finished) {
    const hMs = +$("hspeed").value;
    const aMs = AI_SPEEDS[+$("aispeed").value] ?? hMs;
    if (!you.done && !watch) {
      tYou += dt;
      while (tYou >= hMs && !you.done) {
        tYou -= hMs;
        const a = queuedDir === null ? 1 : you.relativeAction(queuedDir);
        queuedDir = null;
        you.step(a);
      }
    }
    if (!ai.done) {
      tAi += dt;
      let guard = 0;
      while (tAi >= aMs && !ai.done && guard++ < 50) {
        tAi -= aMs;
        ai.step(aiAction());
        thinkAI();
      }
    }
    if ((you.done || watch) && ai.done) finish();
    drawAll();
  }
  requestAnimationFrame(tick);
}

function finish() {
  finished = true;
  running = false;
  const cells = n * n;
  const yf = you.length / cells, af = ai.length / cells;
  let verdict = yf > af ? "You filled more of the board. Nice!" : yf < af ? "The tiny AI filled more of the board." : "A tie!";
  if (you.won) verdict = "You filled the whole board!";
  if (watch) verdict = ai.won ? "The AI filled the whole board." : `The AI filled ${(100 * af).toFixed(0)}% of the board.`;
  const why = (g) => g.won ? "won" : ["", "hit a wall", "hit itself", "starved"][g.death];
  $("summary-body").innerHTML = `<p>${verdict}</p><table>
    <tr><th></th><th>You</th><th>AI</th></tr>
    <tr><td>Length</td><td>${you.length}</td><td>${ai.length}</td></tr>
    <tr><td>Board filled</td><td>${(100 * yf).toFixed(0)}%</td><td>${(100 * af).toFixed(0)}%</td></tr>
    <tr><td>Steps</td><td>${you.steps}</td><td>${ai.steps}</td></tr>
    <tr><td>Ended because</td><td>${why(you)}</td><td>${why(ai)}</td></tr></table>`;
  $("summary").hidden = false;
  $("again").focus();
  if ($("study").checked && !watch) recordStudy();
}

function recordStudy() {
  const rows = store.get("tsb.study", []);
  rows.push({ board: n, game_index: studyIndex, seed, length: you.length, fill: +(you.length / (n * n)).toFixed(4),
              won: you.won, steps: you.steps, death: ["none", "wall", "self", "starve"][you.death],
              speed_ms: +$("hspeed").value, time: new Date().toISOString() });
  store.set("tsb.study", rows);
  studyIndex = (studyIndex + 1) % 10;
  $("study-progress").textContent = `${rows.filter((r) => r.board === n).length} games saved on ${n} × ${n}`;
}

function downloadCSV() {
  const rows = store.get("tsb.study", []);
  if (!rows.length) { setStatus("No study games saved yet. Turn on study mode and play a few games."); return; }
  const cols = Object.keys(rows[0]);
  const csv = [cols.join(","), ...rows.map((r) => cols.map((c) => r[c]).join(","))].join("\n");
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([csv], { type: "text/csv" }));
  a.download = "human_baseline.csv";
  a.click();
}

// ---------------------------------------------------------------------------
function css(v) { return getComputedStyle(document.documentElement).getPropertyValue(v).trim(); }

function draw(canvas, g) {
  const ctx = canvas.getContext("2d");
  const W = canvas.width, c = W / g.n;
  const col = { cell: css("--cell"), alt: css("--cell-alt"), snake: css("--snake"), head: css("--snake-head"),
                food: css("--food"), dead: css("--dead") };
  for (let r = 0; r < g.n; r++) for (let k = 0; k < g.n; k++) {
    ctx.fillStyle = (r + k) % 2 ? col.alt : col.cell;
    ctx.fillRect(k * c, r * c, c, c);
  }
  if (g.food >= 0) {
    const fr = Math.floor(g.food / g.n), fc = g.food % g.n;
    ctx.fillStyle = col.food;
    ctx.beginPath(); ctx.arc(fc * c + c / 2, fr * c + c / 2, c * 0.32, 0, 7); ctx.fill();
  }
  const cells = g.bodyCells();
  // connecting line first, so the snake reads as one shape under its segments
  ctx.strokeStyle = col.snake; ctx.lineWidth = c * 0.34; ctx.lineCap = "round"; ctx.lineJoin = "round";
  ctx.globalAlpha = 0.45;
  ctx.beginPath();
  cells.forEach((i, j) => {
    const x = (i % g.n) * c + c / 2, y = Math.floor(i / g.n) * c + c / 2;
    j ? ctx.lineTo(x, y) : ctx.moveTo(x, y);
  });
  ctx.stroke();
  const pad = c * 0.1;
  cells.forEach((i, j) => {
    const r = Math.floor(i / g.n), k = i % g.n;
    ctx.fillStyle = j === 0 ? (g.done && !g.won ? col.dead : col.head) : col.snake;
    ctx.globalAlpha = j === 0 ? 1 : 0.55 + 0.45 * (1 - j / cells.length);
    ctx.beginPath();
    ctx.roundRect(k * c + pad, r * c + pad, c - 2 * pad, c - 2 * pad, c * 0.22);
    ctx.fill();
  });
  ctx.globalAlpha = 1;
}

function stats(g) {
  const fill = Math.round((100 * g.length) / (g.n * g.n));
  const end = g.done ? (g.won ? " · won!" : " · out") : "";
  return `length ${g.length} · ${fill}% filled${end}`;
}

function drawAll() {
  draw($("you"), you);
  draw($("ai"), ai);
  $("you-stats").textContent = stats(you);
  $("ai-stats").textContent = stats(ai);
}

function renderBrain() {
  const names = ["turn left", "go straight", "turn right"];
  const best = argmax(lastProbs);
  $("probs").innerHTML = names.map((nm, i) => `<div class="bar ${i === best ? "chosen" : ""}">
    <span class="lbl">${nm}</span><span class="track"><span class="fill" style="width:${(100 * lastProbs[i]).toFixed(1)}%"></span></span>
    <span class="val">${(100 * lastProbs[i]).toFixed(0)}%</span></div>`).join("");
  if (model.hamiltonian) {
    $("inputs").innerHTML = `<p class="more">The Hamiltonian player has no inputs: it just follows its fixed loop.</p>`;
    return;
  }
  const feats = model.data.features;
  // Order inputs by how much they're currently pushing the first layer.
  const W = model.data.layers[0].W;
  const order = feats.map((f, i) => [i, Math.abs(lastX[i] || 0) * Math.hypot(...W[i])]);
  if (feats.length > 16) order.sort((a, b) => b[1] - a[1]);
  const shown = order.slice(0, 16);
  $("inputs").innerHTML = shown.map(([i]) => {
    const v = lastX[i] || 0;
    const w = Math.min(100, Math.abs(v) * 100);
    return `<div class="bar"><span class="lbl" title="${feats[i]}">${PLAIN[feats[i]] || feats[i]}</span>
      <span class="track"><span class="fill ${v < 0 ? "neg" : ""}" style="width:${w}%"></span></span>
      <span class="val">${v.toFixed(2)}</span></div>`;
  }).join("") + (feats.length > 16 ? `<p class="more">Showing the 16 most active of ${feats.length} inputs.</p>` : "");
}

// ---------------------------------------------------------------------------
function start() {
  if (finished) return;
  if (!running) { running = true; lastT = performance.now(); setStatus("Go! Eat the orange food. Don't hit the walls or yourself."); }
}

function watchAI() {
  newGame(true);
  watch = true;
  $("you").closest(".card").classList.add("idle");
  running = true; lastT = performance.now();
  setStatus("Watching the AI play alone. Press New game to play yourself.");
}

function onDir(d) {
  queuedDir = d;
  start();
}

document.addEventListener("keydown", (e) => {
  if (e.target.tagName === "SELECT" || e.target.tagName === "INPUT") {
    if (!(e.code in KEYS)) return;
    e.target.blur();
  }
  if (e.code in KEYS) { e.preventDefault(); onDir(KEYS[e.code]); }
  else if (e.code === "Space") {
    e.preventDefault();
    if (finished) { newGame($("study").checked); return; }
    if (running) { paused = !paused; setStatus(paused ? "Paused. Press space to continue." : "Go!"); }
  }
});

let touch = null;
$("you").addEventListener("touchstart", (e) => { const t = e.touches[0]; touch = [t.clientX, t.clientY]; }, { passive: true });
$("you").addEventListener("touchmove", (e) => e.preventDefault(), { passive: false });
$("you").addEventListener("touchend", (e) => {
  if (!touch) return;
  const t = e.changedTouches[0];
  const dx = t.clientX - touch[0], dy = t.clientY - touch[1];
  touch = null;
  if (Math.max(Math.abs(dx), Math.abs(dy)) < 20) { start(); return; }
  onDir(Math.abs(dx) > Math.abs(dy) ? (dx > 0 ? 1 : 3) : (dy > 0 ? 2 : 0));
});

$("model").addEventListener("change", selectModel);
$("board").addEventListener("change", () => { n = +$("board").value; studyIndex = 0; newGame(true); });
$("newgame").addEventListener("click", () => newGame(false));
$("watch").addEventListener("click", watchAI);
$("again").addEventListener("click", () => newGame($("study").checked));
$("aispeed").addEventListener("input", () => { $("aispeed-label").textContent = AI_SPEED_LABELS[+$("aispeed").value]; });
$("study").addEventListener("change", () => { studyIndex = 0; $("study-progress").textContent = ""; newGame(true); });
$("download").addEventListener("click", downloadCSV);
$("clear").addEventListener("click", () => { store.set("tsb.study", []); setStatus("Saved study games cleared."); });
$("share").addEventListener("click", async () => {
  const txt = `Tiny Snake Brains (${n}×${n}, seed ${seed}): me ${you.length} vs a ${model.param_count ?? model.data?.param_count}-parameter AI ${ai.length}. ${location.href}`;
  try { await navigator.clipboard.writeText(txt); $("share").textContent = "Copied!"; }
  catch { prompt("Copy this:", txt); }
  setTimeout(() => ($("share").textContent = "Copy result"), 1500);
});
window.matchMedia("(prefers-color-scheme: dark)").addEventListener?.("change", drawAll);

loadModels().then(() => requestAnimationFrame((t) => { lastT = t; tick(t); }));
