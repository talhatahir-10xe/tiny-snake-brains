"""E8: inside the smallest winner.

For the smallest model at the best mastery level per board size:
  1. weight diagram (inputs -> hidden -> actions, line width = |weight|)
  2. decision table/map: what it does for each situation
  3. "the AI in N lines": fit a decision tree to the model's own choices on the
     states it visits, grow it until it agrees >= 99%, then *play* the tree and
     check it performs as well; print it as if-statements
  4. gameplay GIF: the tiny winner vs. greedy vs. Hamiltonian, same seed
Outputs: figures/F12_*.svg|png, figures/F2_gameplay_n*.gif, results/e8_*.json|txt
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageDraw

from snakelab.plotstyle import setup, save, plt, BLUE, ORANGE, AQUA, MUTED, TEXT, GRID
from snakelab.env_batched import BatchedSnake
from snakelab.env_reference import SnakeGame
from snakelab.evaluate import eval_seeds, rollout, metrics, train_seeds
from snakelab.safety import pace
from snakelab.features import compute_features
from snakelab.features_reference import features as ref_features
from snakelab.feature_spec import PLAIN
from snakelab.baselines import make_baseline, hamiltonian_actions_reference
from snakelab.runner import load_policy, RESULTS

DEV = "cuda" if torch.cuda.is_available() else "cpu"
F = ROOT / "figures"
ACTIONS = ["left", "straight", "right"]


def pick_winner(n):
    fr = pd.read_csv(RESULTS / "frontier.csv")
    fr = fr[(fr.board == n) & fr.params.notna() & (fr.inputs_allowed == "any")]
    if fr.empty:
        return None, None
    order = ["win>=90%", "fill>=90%", "win>=50%", "fill>=75%", "fill>=50%"]
    fr = fr.assign(o=fr.level.map({k: i for i, k in enumerate(order)})).sort_values("o")
    r = fr.iloc[0]
    return load_policy(r.job_id, r.run), r.level


# ---------------------------------------------------------------------------
def weight_diagram(pol, n, level):
    layers = pol.layers
    feats = pol.features
    fig, ax = plt.subplots(figsize=(8, max(3.2, 0.42 * len(feats) + 1)))
    ax.axis("off")
    cols = [len(feats)] + [l["W"].shape[1] for l in layers]
    xs = np.linspace(0, 1, len(cols))
    ys = [np.linspace(0.95, 0.05, c) if c > 1 else np.array([0.5]) for c in cols]
    wmax = max(l["W"].abs().max().item() for l in layers)
    for li, l in enumerate(layers):
        W = l["W"].numpy()
        for i in range(W.shape[0]):
            for j in range(W.shape[1]):
                w = W[i, j]
                ax.plot([xs[li], xs[li + 1]], [ys[li][i], ys[li + 1][j]], color=BLUE if w > 0 else ORANGE,
                        lw=0.3 + 4.5 * abs(w) / wmax, alpha=0.25 + 0.65 * abs(w) / wmax, solid_capstyle="round")
    for k, (x, y) in enumerate(zip(xs, ys)):
        ax.scatter([x] * len(y), y, s=110, color="white", edgecolor=TEXT, zorder=3, lw=1.2)
    for i, f in enumerate(feats):
        ax.text(xs[0] - 0.035, ys[0][i], PLAIN.get(f, f), ha="right", va="center", fontsize=9)
    for j, a in enumerate(ACTIONS):
        ax.text(xs[-1] + 0.035, ys[-1][j], a, ha="left", va="center", fontsize=10, fontweight="bold")
    ax.set_xlim(-0.45, 1.15)
    nice = {"win>=90%": "wins 90%+ of games", "win>=50%": "wins 50%+ of games", "fill>=90%": "fills 90%+ of the board",
            "fill>=75%": "fills 75%+ of the board", "fill>=50%": "fills 50%+ of the board"}.get(level, level)
    ax.set_title(f"The smallest model that {nice} on {n}×{n}: {pol.param_count} parameters "
                 f"({pol.weight_bytes} bytes)\nline width = weight size; blue = positive, orange = negative",
                 fontsize=10.5, loc="left")
    save(fig, F / f"F12a_weights_n{n}")


def visited_states(pol, n, games=1000):
    """Features of every state the model visits on training-style seeds (not eval seeds)."""
    p = pol.to(DEV)
    env = BatchedSnake(n, train_seeds(999, 0, games), device=DEV)
    X, A = [], []

    def act(env):
        x = compute_features(env, p.features)
        a = p.logits(x).argmax(1)
        alive = ~env.done
        X.append(x[alive].cpu()); A.append(a[alive].cpu())
        return a

    with torch.no_grad():
        rollout(env, act)
    return torch.cat(X).numpy(), torch.cat(A).numpy()


def decision_table(pol, n, X, A):
    """If every input is binary, the whole policy is a lookup table: show the rows it actually uses."""
    binary = np.all(np.isin(X, [0.0, 1.0]), axis=0)
    out = {}
    if binary.all() and X.shape[1] <= 10:
        keys, counts = np.unique(X, axis=0, return_counts=True)
        p = pol.to("cpu")
        rows = []
        for k, c in sorted(zip(keys, counts), key=lambda t: -t[1]):
            a = int(p.logits(torch.tensor(k, dtype=torch.float32)[None]).argmax())
            rows.append({"situation": {f: int(v) for f, v in zip(pol.features, k)}, "action": ACTIONS[a],
                         "share_of_steps": round(float(c / counts.sum()), 4)})
        out["table"] = rows
    return out


def decision_map(pol, n, X):
    """2D slice over the two continuous inputs that most often change the model's decision
    (shuffling one across visited states), others held at their median. Skipped if flat."""
    cont = [i for i in range(X.shape[1]) if len(np.unique(X[:, i])) > 3]
    if len(cont) < 2:
        return False
    p = pol.to("cpu")
    Xt = torch.tensor(X[:20000], dtype=torch.float32)
    base_a = p.logits(Xt).argmax(1)
    rng = np.random.default_rng(0)
    flips = {}
    for i in cont:
        Xs = Xt.clone()
        Xs[:, i] = Xs[rng.permutation(len(Xs)), i]
        flips[i] = (p.logits(Xs).argmax(1) != base_a).float().mean().item()
    i, j = sorted(cont, key=lambda k: -flips[k])[:2]
    if flips[i] < 0.01:
        return False
    gx = np.linspace(X[:, i].min(), X[:, i].max(), 120)
    gy = np.linspace(X[:, j].min(), X[:, j].max(), 120)
    base = np.median(X, 0)
    G = np.tile(base, (120 * 120, 1))
    xx, yy = np.meshgrid(gx, gy)
    G[:, i], G[:, j] = xx.ravel(), yy.ravel()
    a = p.logits(torch.tensor(G, dtype=torch.float32)).argmax(1).numpy().reshape(120, 120)
    if len(np.unique(a)) < 2:
        return False
    from matplotlib.colors import ListedColormap
    fig, ax = plt.subplots(figsize=(5.5, 4.4))
    ax.imshow(a, origin="lower", extent=[gx[0], gx[-1], gy[0], gy[-1]], aspect="auto",
              cmap=ListedColormap([ORANGE, GRID, BLUE]), vmin=0, vmax=2)
    ax.grid(False)
    ax.set_xlabel(PLAIN.get(pol.features[i], pol.features[i]))
    ax.set_ylabel(PLAIN.get(pol.features[j], pol.features[j]))
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=ORANGE, label="turn left"), Patch(color=GRID, label="straight"),
                       Patch(color=BLUE, label="turn right")], loc="upper right", fontsize=8.5, frameon=True)
    ax.set_title(f"What it does as two inputs change ({n}×{n}; others at typical values)", fontsize=10)
    save(fig, F / f"F12b_decision_map_n{n}")
    return True


def _play(n, seeds, feats, decide):
    env = BatchedSnake(n, seeds, device=DEV)

    def act(e):
        return decide(compute_features(e, feats))

    with torch.no_grad():
        rollout(env, act)
    return metrics(env)


def tree_policy(pol, n, X, A):
    """Grow a decision tree on the model's own choices until it *plays* about as well as the model.

    Agreement alone is a trap: a tree can copy 99% of the moves and still lose most games,
    because the 1% it gets wrong are the moves that decide them. Selection uses training
    seeds; the chosen tree is then scored on the usual evaluation seeds."""
    from sklearn.tree import DecisionTreeClassifier, export_text
    sel_seeds = train_seeds(0x7EE0 + n, 0, 300)
    p = pol.to(DEV)
    ref = _play(n, sel_seeds, pol.features, lambda x: p.logits(x).argmax(1))
    ref_score = ref["mean_fill"] + ref["win_rate"]
    curve, chosen, first99 = [], None, None
    for leaves in [2, 3, 4, 5, 6, 8, 10, 12, 16, 20, 24, 32, 48, 64, 96, 128]:
        pace()
        t = DecisionTreeClassifier(max_leaf_nodes=leaves, random_state=0).fit(X, A)
        agree = float((t.predict(X) == A).mean())
        m = _play(n, sel_seeds, pol.features,
                  lambda x, t=t: torch.tensor(t.predict(x.cpu().numpy()), device=DEV))
        curve.append({"leaves": int(t.get_n_leaves()), "agreement": agree, "fill": m["mean_fill"],
                      "win": m["win_rate"]})
        if first99 is None and agree >= 0.99:
            first99 = curve[-1]
        if m["mean_fill"] + m["win_rate"] >= ref_score - 0.03:
            chosen = t
            break
        chosen = t
    t = chosen
    text = export_text(t, feature_names=list(pol.features), class_names=ACTIONS, decimals=3)
    m = _play(n, eval_seeds(n, 1000), pol.features, lambda x: torch.tensor(t.predict(x.cpu().numpy()), device=DEV))
    code = tree_to_python(t, list(pol.features))
    agree = float((t.predict(X) == A).mean())
    _tree_curve_fig(curve, ref, n, pol)
    return {"leaves": int(t.get_n_leaves()), "depth": int(t.get_depth()), "agreement": agree,
            "tree_eval": m, "lines_of_code": code.count("\n") + 1, "model_on_selection_games": ref,
            "curve": curve, "first_tree_with_99pct_agreement": first99}, text, code


def _tree_curve_fig(curve, ref, n, pol):
    d = pd.DataFrame(curve)
    fig, ax = plt.subplots(figsize=(6.8, 3.8))
    ax.plot(d.leaves, d.agreement, marker="o", color=MUTED, label="agrees with the network (share of moves)")
    ax.plot(d.leaves, d.win, marker="o", color=BLUE, label="tree's own win rate when it plays")
    ax.axhline(ref["win_rate"], color=BLUE, ls=":", lw=1)
    ax.text(d.leaves.min(), ref["win_rate"] + 0.01, f"the network itself wins {ref['win_rate']:.0%}", va="bottom",
            ha="left", fontsize=8.5, color=BLUE)
    ax.set_xscale("log", base=2)
    ax.set_xticks(d.leaves, [str(x) for x in d.leaves])
    ax.set_ylim(0, 1.06)
    ax.set_xlabel("decision-tree size (leaves = rules); scored on 300 separate selection games")
    ax.set_title(f"Copying the {pol.param_count}-parameter network as rules ({n}×{n})", fontsize=11)
    ax.legend(fontsize=8.5, loc="lower right")
    save(fig, F / f"F12c_tree_curve_n{n}")


def tree_to_python(t, feats):
    tr = t.tree_
    lines = ["def move(x):  # x: dict of input name -> value; returns 'left' | 'straight' | 'right'"]

    def rec(node, depth):
        ind = "    " * depth
        if tr.feature[node] < 0:
            lines.append(f"{ind}return '{ACTIONS[int(np.argmax(tr.value[node]))]}'")
            return
        f, thr = feats[tr.feature[node]], tr.threshold[node]
        lines.append(f"{ind}if x['{f}'] <= {thr:.3f}:")
        rec(tr.children_left[node], depth + 1)
        lines.append(f"{ind}else:")
        rec(tr.children_right[node], depth + 1)

    rec(0, 1)
    return "\n".join(lines)


# ---------------------------------------------------------------------------
COL = {"bg": (247, 247, 245), "cell": (241, 239, 232), "alt": (235, 233, 226), "snake": (24, 95, 165),
       "head": (12, 68, 124), "food": (239, 159, 39), "dead": (163, 45, 45), "text": (29, 29, 27)}


def _font(size):
    from PIL import ImageFont
    for f in ["/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "DejaVuSans.ttf"]:
        try:
            return ImageFont.truetype(f, size)
        except OSError:
            pass
    return ImageFont.load_default()


def draw_board(g, cell=18):
    n = g.n
    im = Image.new("RGB", (n * cell, n * cell), COL["cell"])
    d = ImageDraw.Draw(im)
    for r in range(n):
        for c in range(n):
            if (r + c) % 2:
                d.rectangle([c * cell, r * cell, (c + 1) * cell - 1, (r + 1) * cell - 1], fill=COL["alt"])
    if g.food >= 0:
        fr, fc = divmod(g.food, n)
        m = max(4, cell // 5)
        d.ellipse([fc * cell + m, fr * cell + m, (fc + 1) * cell - m - 1, (fr + 1) * cell - m - 1], fill=COL["food"])
    body = list(g.body)
    for k, (r, c) in enumerate(body):
        col = (COL["dead"] if g.done and not g.won else COL["head"]) if k == 0 else COL["snake"]
        m = max(2, cell // 12)
        d.rounded_rectangle([c * cell + m, r * cell + m, (c + 1) * cell - m - 1, (r + 1) * cell - m - 1],
                            radius=max(3, cell // 5), fill=col)
    return im


def gameplay_gif(pol, n, level, seed_index=0, max_frames=450):
    seed = eval_seeds(n, 20)[seed_index]
    p = pol.to("cpu")
    players = [(f"AI, {p.param_count} params", "pol"), ("greedy", "greedy"), ("Hamiltonian cycle", "ham")]
    games = [SnakeGame(n, seed) for _ in players]
    frames = []
    cell = 34 if n <= 6 else 26 if n <= 8 else 22
    skip = 2 if n <= 6 else 6 if n <= 8 else 8   # show every k-th step so slow, safe players can finish
    W = n * cell
    font = _font(13)
    for t in range(max_frames * skip):
        if t % 8 == 0:
            pace()
        if t % skip == 0 or all(g.done for g in games):   # always draw the final position
            canvas = Image.new("RGB", (3 * W + 40, W + 40), COL["bg"])
            d = ImageDraw.Draw(canvas)
            for k, ((name, kind), g) in enumerate(zip(players, games)):
                canvas.paste(draw_board(g, cell), (10 + k * (W + 10), 32))
                status = " · won" if g.won else " · died" if g.done else ""
                d.text((10 + k * (W + 10), 9), f"{name} · {g.length}{status}", fill=COL["text"], font=font)
            frames.append(canvas)
        if all(g.done for g in games):
            break
        for (name, kind), g in zip(players, games):
            if g.done:
                continue
            if kind == "pol":
                x = torch.tensor(ref_features(g, p.features), dtype=torch.float32)[None]
                a = int(p.logits(x).argmax())
            elif kind == "ham":
                a = hamiltonian_actions_reference(g)
            else:
                safe = [a for a in (1, 0, 2) if not g.is_deadly(a)]
                fx = ref_features(g, ["food_is_F", "food_is_L", "food_is_R"])
                pref = [a for a, f in zip((1, 0, 2), fx) if f and a in safe]
                a = pref[0] if pref else (safe[0] if safe else 1)
            g.step(a)
    frames += [frames[-1]] * 25
    out = F / f"F2_gameplay_n{n}.gif"
    frames[0].save(out, save_all=True, append_images=frames[1:], duration=70, loop=0, optimize=True)
    return str(out)


def main(boards=(6, 8, 10)):
    setup()
    sp = RESULTS / "e8_summary.json"
    summary = json.loads(sp.read_text()) if sp.exists() else {}
    for n in boards:
        pol, level = pick_winner(n)
        if pol is None:
            continue
        print(f"E8 N={n}: {pol.name} ({pol.param_count} params, {len(pol.features)} inputs) level {level}")
        weight_diagram(pol, n, level)
        X, A = visited_states(pol, n)
        info = {"model": pol.name, "level": level, "params": pol.param_count, "bytes": pol.weight_bytes,
                "features": pol.features, "visited_states": int(len(X))}
        info.update(decision_table(pol, n, X, A))
        info["decision_map"] = decision_map(pol, n, X)
        tinfo, text, code = tree_policy(pol, n, X, A)
        info["tree"] = tinfo
        (RESULTS / f"e8_tree_n{n}.txt").write_text(text)
        (RESULTS / f"e8_tree_n{n}.py").write_text(code + "\n")
        info["gif"] = gameplay_gif(pol, n, level)
        summary[str(n)] = info
        sp.write_text(json.dumps(summary, indent=1, default=str))
        f99 = tinfo.get("first_tree_with_99pct_agreement") or {}
        if f99:
            print(f"  first tree with 99% agreement: {f99['leaves']} leaves, plays fill {f99['fill']:.3f} win {f99['win']:.3f}")
        print(f"  tree: {tinfo['leaves']} leaves, agrees {tinfo['agreement']:.3f}, "
              f"plays fill {tinfo['tree_eval']['mean_fill']:.3f} win {tinfo['tree_eval']['win_rate']:.3f}")


if __name__ == "__main__":
    main()
