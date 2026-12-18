"""Regenerate every figure from the CSVs in results/. Skips figures whose data isn't there yet.

    python3 scripts/make_figures.py
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from snakelab.plotstyle import (setup, save, plt, BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED, SERIES,
                                MUTED, TEXT, GRID, SEQ_BLUES)
from snakelab.feature_spec import GROUP_OF, TIER, PLAIN, GROUPS
from snakelab.models import LADDER, param_count
from snakelab.runner import run_set

R = ROOT / "results"
F = ROOT / "figures"
ARCH_LABEL = {"linear": "linear", **{f"mlp_h{h}": f"h{h}" for h in [1, 2, 3, 4, 5, 6, 8, 12, 16, 24, 32, 64]}}
made = []


def have(*names):
    return all((R / n).exists() for n in names)


def runs():
    return pd.read_csv(R / "runs.csv") if have("runs.csv") else pd.DataFrame()


def score(df):
    return df.mean_fill + df.win_rate


# ---------------------------------------------------------------------------
def fig_throughput():
    if not have("arena_benchmark.csv"):
        return
    df = pd.read_csv(R / "arena_benchmark.csv")
    if "impl" not in df:
        return
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.9), sharey=True)
    for ax, mode, title in [(axes[0], "cheap", "49 inputs (no flood fill)"), (axes[1], "all", "All 55 inputs")]:
        for impl, color, lab in [("gpu-compiled", BLUE, "GPU, torch.compile"), ("gpu-eager", ORANGE, "GPU, eager"),
                                 ("cpu-eager", AQUA, "CPU, eager")]:
            d = df[(df.impl == impl) & (df["mode"] == mode) & (df.n == 8)].sort_values("batch")
            if len(d):
                ax.plot(d.batch, d.game_steps_per_s, marker="o", ms=5, color=color, label=lab)
                ax.annotate(f"{d.game_steps_per_s.iloc[-1] / 1e6:.1f}M" if d.game_steps_per_s.iloc[-1] > 1e6
                            else f"{d.game_steps_per_s.iloc[-1] / 1e3:.0f}k",
                            (d.batch.iloc[-1], d.game_steps_per_s.iloc[-1]), xytext=(6, 0),
                            textcoords="offset points", va="center", fontsize=9, color=TEXT)
        ax.set_xscale("log", base=2); ax.set_yscale("log")
        ax.set_xticks([64, 256, 1024, 4096, 16384]); ax.set_xticklabels(["64", "256", "1k", "4k", "16k"])
        ax.set_title(title, fontsize=11)
        ax.set_xlabel("games simulated at once")
    axes[0].set_ylabel("game steps per second (8×8 board)")
    axes[1].legend(loc="upper left")
    fig.suptitle("The arena: thousands of games at once on one laptop GPU", x=0.06, ha="left", fontweight="bold")
    fig.tight_layout()
    save(fig, F / "F3_throughput"); made.append("F3_throughput")


def fig_thermal():
    if not have("thermal_log.csv"):
        return
    import matplotlib.dates as mdates
    df = pd.read_csv(R / "thermal_log.csv", on_bad_lines="skip")
    df["t"] = pd.to_datetime(df.timestamp, errors="coerce")
    d = df.dropna(subset=["t"]).sort_values("t").copy()
    for c in ("gpu_c", "cpu_c"):
        d[c] = pd.to_numeric(d[c], errors="coerce")
    # break the lines where nothing was logged (no job running) instead of drawing straight segments
    gap = d.t.diff().dt.total_seconds().fillna(0) > 60
    d["seg"] = gap.cumsum()
    d["gpu_s"] = d.groupby("seg").gpu_c.transform(lambda x: x.rolling(6, min_periods=1).mean())
    d["cpu_s"] = d.groupby("seg").cpu_c.transform(lambda x: x.rolling(6, min_periods=1).mean())
    resting = d.state.isin(["cooling_break", "paused_hot", "between_runs"])
    hot = d.state.eq("paused_hot")
    fig, axes = plt.subplots(2, 1, figsize=(10, 5.2), sharex=True)
    day = d.t.min().normalize()
    marks = [(day + pd.Timedelta(hours=6, minutes=55), "in-loop pacer"),
             (day + pd.Timedelta(hours=8), "pacer retuned")]
    for ax, col, color, name, lines in [
            (axes[0], "gpu_s", BLUE, "GPU", [(75, "pause 75 °C"), (82, "stop 82 °C")]),
            (axes[1], "cpu_s", ORANGE, "CPU (package)", [(85, "pause 85 °C"), (97, "stop 97 °C")])]:
        ax.fill_between(d.t, 0, 1, where=resting, transform=ax.get_xaxis_transform(), color=GRID, alpha=0.8,
                        lw=0, step="post", label="scheduled break")
        ax.fill_between(d.t, 0, 1, where=hot, transform=ax.get_xaxis_transform(), color=ORANGE, alpha=0.18,
                        lw=0, step="post", label="paused: too hot")
        for _, g in d.groupby("seg"):
            ax.plot(g.t, g[col], color=color, lw=1.3)
        for y, lab in lines:
            ax.axhline(y, color=MUTED, ls=":", lw=1)
            ax.text(d.t.min(), y + 0.6, lab, va="bottom", ha="left", fontsize=8.5, color=MUTED)
        for x, lab in marks:
            if d.t.min() < x < d.t.max():
                ax.axvline(x, color=TEXT, lw=0.9, ls="--")
        ax.set_ylim(35, 101)
        ax.set_ylabel("°C (30 s avg)")
        ax.set_title(name, loc="left", fontsize=10.5)
    for x, lab in marks:
        if d.t.min() < x < d.t.max():
            axes[0].text(x, 100, " " + lab, va="top", ha="left", fontsize=8.5)
    axes[0].legend(loc="lower right", fontsize=8.5, ncol=2)
    axes[1].xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
    axes[1].set_xlabel("time of night (PKT)")
    fig.suptitle("Keeping the laptop alive: temperatures through the night", x=0.01, ha="left",
                 fontweight="bold", fontsize=12)
    save(fig, F / "F4_thermal"); made.append("F4_thermal")
    train = d[d.context.notna() & ~resting]
    after = train[train.t >= marks[1][0]]
    summ = {"hours_logged": float(len(d) * 5 / 3600), "gpu_max": float(d.gpu_c.max()),
            "cpu_max_30s": float(d.cpu_s.max()), "resting_fraction": float(resting.mean()),
            "pauses_hot": int((hot & ~hot.shift(fill_value=False)).sum()),
            "after_retune": {"gpu_mean": float(after.gpu_c.mean()), "gpu_p95": float(after.gpu_c.quantile(.95)),
                             "hot_pause_fraction": float(d[d.t >= marks[1][0]].state.eq("paused_hot").mean())}}
    (R / "thermal_summary.json").write_text(json.dumps(summ, indent=1))


def fig_baselines():
    if not have("baselines.csv"):
        return
    df = pd.read_csv(R / "baselines.csv")
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.5))
    for i, (pol, c) in enumerate([("random", MUTED), ("greedy", ORANGE), ("hamiltonian", BLUE)]):
        d = df[df.policy == pol]
        axes[0].plot(d.board, d.mean_fill, marker="o", color=c, label=pol)
        axes[1].plot(d.board, d.steps_per_food, marker="o", color=c, label=pol)
    axes[0].set_title("Board filled (mean)"); axes[0].set_ylim(0, 1.05); axes[0].set_xlabel("board size N")
    axes[1].set_title("Steps per food (lower is quicker)"); axes[1].set_yscale("log"); axes[1].set_xlabel("board size N")
    axes[0].legend()
    fig.tight_layout()
    save(fig, F / "F0_baselines"); made.append("F0_baselines")


def fig_curves():
    """Small multiples: one panel per model size, one line per seed (seed spread is a finding)."""
    for job in ["core_n6", "core_n8", "core_n10"]:
        p = R / "curves" / f"{job}.csv"
        if not p.exists():
            continue
        n = int(job.split("_n")[1])
        df = pd.read_csv(p)
        df = df[df.run.str.startswith("ALL_")].copy()
        df["arch"] = df.run.str.replace(r"^ALL_", "", regex=True).str.replace(r"_s\d+$", "", regex=True)
        archs = [a for a in LADDER if a in set(df.arch)]
        fig, axes = plt.subplots(1, len(archs), figsize=(1.75 * len(archs) + 0.6, 2.9), sharey=True)
        axes = np.atleast_1d(axes)
        for ax, a in zip(axes, archs):
            for run, g in df[df.arch == a].groupby("run"):
                ax.plot(g.gen, g.val_fill, color=BLUE, lw=1.6, alpha=0.9)
            ax.set_title(f"{ARCH_LABEL[a]}\n{param_count(a, 55):,} params", fontsize=10)
            ax.set_ylim(0, 1.02)
            ax.axhline(1.0, color="#c9c7bf", lw=0.8, zorder=0)
            ax.set_xlabel("generation", fontsize=9)
        axes[0].set_ylabel("validation fill")
        fig.suptitle(f"Learning on {n}×{n} with all 55 inputs: one line per seed", fontsize=12, fontweight="bold", x=0.01, ha="left")
        fig.tight_layout()
        save(fig, F / f"curves_{job}"); made.append(f"curves_{job}")


def fig_importance():
    for n, tag in [(6, ""), (8, ""), (10, ""), (6, "_nosearch"), (8, "_nosearch")]:
        p = R / f"importance_scramble{tag}_n{n}.csv"
        if not p.exists():
            continue
        df = pd.read_csv(p)
        feat = df[df.kind == "feature"].groupby("name").drop_score.agg(["mean", "std", "count"]).reset_index()
        feat["ci"] = 1.96 * feat["std"].fillna(0) / np.sqrt(feat["count"])
        feat = feat.sort_values("mean", ascending=True)
        top = pd.concat([feat.tail(20), feat[feat.name.str.startswith("decoy")]]).drop_duplicates("name")
        top = top.sort_values("mean")
        fig, axes = plt.subplots(1, 2, figsize=(11, 6.2), gridspec_kw={"width_ratios": [1.6, 1]})
        ax = axes[0]
        colors = [ORANGE if nm.startswith("decoy") else BLUE for nm in top.name]
        ax.barh(range(len(top)), top["mean"], xerr=top["ci"], color=colors, height=0.7,
                error_kw={"ecolor": MUTED, "lw": 1})
        ax.set_yticks(range(len(top)))
        ax.set_yticklabels([PLAIN.get(nm, nm) for nm in top.name], fontsize=9)
        ax.axvline(0, color=MUTED, lw=0.8)
        ax.set_xlabel("drop in score (fill + win rate) when scrambled")
        ax.set_title("Top 20 single inputs (decoys in orange)", loc="left", fontsize=10.5)
        fig.suptitle(f"Scramble test, {n}×{n}" + (": models trained without flood fills" if tag else ""),
                     x=0.01, ha="left", fontweight="bold", fontsize=12)
        grp = df[df.kind == "group"].groupby("name").drop_score.agg(["mean", "std", "count"]).reset_index()
        single = df[(df.kind == "feature") & df.name.isin([g for g in GROUPS if len(GROUPS[g]) == 1])]
        grp["ci"] = 1.96 * grp["std"].fillna(0) / np.sqrt(grp["count"])
        grp = grp.sort_values("mean")
        ax = axes[1]
        ax.barh(range(len(grp)), grp["mean"], xerr=grp["ci"], height=0.7,
                color=[ORANGE if g == "decoy" else AQUA for g in grp.name], error_kw={"ecolor": MUTED, "lw": 1})
        ax.set_yticks(range(len(grp))); ax.set_yticklabels(grp.name)
        ax.axvline(0, color=MUTED, lw=0.8)
        ax.set_title("Whole groups scrambled together", loc="left", fontsize=10.5)
        ax.set_xlabel("drop in score")
        fig.tight_layout(rect=(0, 0, 1, 0.97))
        save(fig, F / f"F6_importance{tag}_n{n}"); made.append(f"F6_importance{tag}_n{n}")


def fig_remove_retrain():
    """Each retrained seed as a dot, against the spread of all-input seeds (the noise floor).
    With only 2 seeds per group a bar of means would overstate small differences."""
    df = runs()
    if df.empty:
        return
    d = df[df.experiment == "E2-remove"].copy()
    if d.empty:
        return
    d["group"] = run_set(d).str.replace("minus-", "")
    d["s"] = score(d)
    base = df[(df.experiment.isin(["E4", "E1"])) & df.run.str.startswith("ALL_mlp_h32_")].copy()
    base["s"] = score(base)
    boards = sorted(d.board.unique())
    fig, axes = plt.subplots(1, len(boards), figsize=(5.6 * len(boards), 4.0), squeeze=False)
    for ax, n in zip(axes[0], boards):
        bb = base[base.board == n].s
        dn = d[d.board == n]
        order = dn.groupby("group").s.mean().sort_values(ascending=False).index.tolist()
        y = {g: i for i, g in enumerate(order)}
        ax.axvspan(bb.min(), bb.max(), color="#e8e6dc", lw=0, zorder=0)
        ax.axvline(bb.mean(), color=MUTED, lw=1, ls="--", zorder=1)
        ax.text(bb.mean(), len(order) - 0.35, f"all inputs\n({len(bb)} seeds)", ha="center", va="bottom",
                fontsize=8.5, color=MUTED)
        for g in order:
            v = dn[dn.group == g].s
            c = ORANGE if g == "decoy" else VIOLET
            ax.plot([v.min(), v.max()], [y[g]] * 2, color=c, lw=1.2, alpha=0.6, zorder=2)
            ax.scatter(v, [y[g]] * len(v), s=46, color=c, edgecolor="white", linewidth=1.5, zorder=3)
        ax.set_yticks(range(len(order)), [f"without {g}" for g in order])
        ax.set_ylim(len(order) - 0.4 + 0.9, -0.6)
        ax.set_xlim(0, 2.05)
        ax.set_title(f"Retrain without one group, {n}×{n} (h32)")
        ax.set_xlabel("score = mean fill + win rate (max 2)")
    fig.tight_layout()
    save(fig, F / "F6b_remove_retrain"); made.append("F6b_remove_retrain")


def fig_gated():
    df = runs()
    if df.empty or "E2-gated" not in set(df.experiment):
        return
    d = df[df.experiment == "E2-gated"]
    rows = []
    for _, r in d.iterrows():
        for f in str(r.features).split("|"):
            rows.append({"board": r.board, "run": r.run, "pen": r.gate_penalty, "feature": f})
    s = pd.DataFrame(rows)
    out = d[["board", "run", "gate_penalty", "n_inputs", "mean_fill", "win_rate", "params"]]
    out.to_csv(R / "gated_summary.csv", index=False)
    boards = sorted(s.board.unique())
    fig, axes = plt.subplots(1, len(boards), figsize=(5.5 * len(boards), 4.2), squeeze=False)
    out = out.assign(decoys_kept=[sum(GROUP_OF.get(f) == "decoy" for f in str(x).split("|")) for x in d.features])
    out.to_csv(R / "gated_summary.csv", index=False)
    for ax, n in zip(axes[0], boards):
        dd = out[out.board == n]
        pens = sorted(dd.gate_penalty.unique())
        cols = [SEQ_BLUES[i] for i in np.linspace(2, len(SEQ_BLUES) - 1, len(pens)).round().astype(int)]
        for pen, c in zip(pens, cols):  # ordered quantity -> one hue, light to dark
            x = dd[dd.gate_penalty == pen]
            ax.scatter(x.n_inputs, x.mean_fill, s=70, color=c, label=f"penalty {pen}", edgecolor="white", lw=1.5, zorder=3)
            for _, r in x.iterrows():
                ax.annotate(f"{r.decoys_kept}/3", (r.n_inputs, r.mean_fill), xytext=(7, -3),
                            textcoords="offset points", fontsize=8.5, color=MUTED)
        ax.set_xlim(0, 58)
        ax.set_xlabel("inputs the model kept switched on (of 55)")
        ax.set_ylabel("mean fill")
        ax.set_title(f"Let the AI choose its inputs, {n}×{n}\n(label: decoys it kept switched on, of 3)", fontsize=11)
        ax.legend()
    fig.tight_layout()
    save(fig, F / "F6c_gated"); made.append("F6c_gated")


def fig_ladder():
    files = sorted(R.glob("elimination_n*.csv"))
    if not files:
        return
    fig, ax = plt.subplots(figsize=(8, 4))
    for p, c in zip(files, [BLUE, ORANGE, AQUA]):
        d = pd.read_csv(p).sort_values("size")
        n = int(d.board.iloc[0])
        ax.plot(d["size"], d["fill"], marker="o", color=c, label=f"{n}×{n} fill")
        ax.plot(d["size"], d["win"], marker="s", ls="--", color=c, alpha=0.7, label=f"{n}×{n} win rate")
        ex = R / f"exhaustive_n{n}.csv"
        if ex.exists():  # the true optimum for the tiny binary sets on the same ladder
            e = pd.read_csv(ex)
            e = e[e.set.str.startswith("ladder")].sort_values("k")
            ax.scatter(e.k, e.best_fill, s=90, facecolor="none", edgecolor=c, lw=1.8, zorder=4,
                       label=f"{n}×{n} best possible fill (every lookup table tried)")
    ax.set_xscale("log")
    ax.set_xticks([1, 2, 3, 4, 6, 10, 16, 24, 55]); ax.set_xticklabels([1, 2, 3, 4, 6, 10, 16, 24, 55])
    ax.invert_xaxis()
    ax.set_xlabel("number of inputs kept (removing the least important each step)")
    ax.set_ylim(0, 1.02)
    ax.set_title("The elimination ladder: how few inputs are enough?")
    ax.legend(ncol=2, fontsize=9)
    save(fig, F / "F7_ladder"); made.append("F7_ladder")


def map_table(n):
    df = runs()
    if df.empty:
        return None
    d = df[(df.board == n) & (df.method == "es") & (df.experiment.isin(["E4", "E1"]))].copy()
    if d.empty:
        return None
    d["set"] = run_set(d)
    d = d[~d.set.str.endswith("-long")]   # the long-training reruns get their own figure (F8b)
    d["score"] = score(d)
    agg = d.groupby(["set", "arch"]).agg(n_inputs=("n_inputs", "first"), params=("params", "first"),
                                          fill_mean=("mean_fill", "mean"), fill_best=("mean_fill", "max"),
                                          win_mean=("win_rate", "mean"), win_best=("win_rate", "max"),
                                          spf=("steps_per_food", "mean"), seeds=("seed", "count"),
                                          max_tier=("max_tier", "first")).reset_index()
    agg.to_csv(R / f"heatmap_n{n}.csv", index=False)
    return agg


def set_label(s):
    """Plain names for input sets on figures."""
    fixed = {"ALL": "all inputs", "NO_SEARCH": "no flood fills", "NO_SEARCH-long": "no flood fills, trained 8× longer",
             "CLASSIC": "classic: danger + food direction", "CLASSIC-long": "classic, trained 8× longer",
             "NO_VIEW": "no 5×5 view"}
    if s in fixed:
        return fixed[s]
    import re
    m = re.fullmatch(r"ladder(\d+)from(\d+)", s)
    if m:
        return f"the {m[2]}×{m[2]} ladder's top {m[1]}"
    if s.startswith("ladder"):
        return f"top {s[6:]} from the ladder"
    return s


def fig_heatmap():
    for n in [6, 8, 10]:
        agg = map_table(n)
        if agg is None or agg.set.nunique() < 2:
            continue
        sets = agg.groupby("set").n_inputs.first()
        # hand-made sets first (by size), then the ladder's sets (by size)
        key = {s: (s.startswith("ladder"), -sets[s]) for s in sets.index}
        sets = sets[sorted(sets.index, key=key.get)]
        archs = [a for a in LADDER if a in set(agg.arch)]
        M = np.full((len(sets), len(archs)), np.nan)
        W = np.full_like(M, np.nan)
        P = np.full_like(M, np.nan)
        for i, s in enumerate(sets.index):
            for j, a in enumerate(archs):
                r = agg[(agg.set == s) & (agg.arch == a)]
                if len(r):
                    M[i, j] = r.fill_best.iloc[0]
                    W[i, j] = r.win_best.iloc[0]
                    P[i, j] = r.params.iloc[0]
        from matplotlib.colors import LinearSegmentedColormap
        cmap = LinearSegmentedColormap.from_list("b", SEQ_BLUES)
        fig, ax = plt.subplots(figsize=(1.25 * len(archs) + 3, 0.62 * len(sets) + 1.8))
        ax.imshow(M, cmap=cmap, vmin=0, vmax=1, aspect="auto")
        ax.grid(False)
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                if np.isnan(M[i, j]):
                    continue
                w = 100 * W[i, j]
                wtxt = f"{w:.1f}%" if 85 <= w < 99.5 else f"{w:.0f}%"   # one decimal near the 90% line
                txt = f"{M[i, j]:.2f}" + (f"\n{wtxt} win" if W[i, j] >= 0.01 else "")
                light = M[i, j] > 0.55
                ax.text(j, i - 0.06, txt, ha="center", va="center", fontsize=8.5, color="white" if light else TEXT)
                ax.text(j + 0.46, i + 0.44, f"{int(P[i, j]):,} p", ha="right", va="bottom", fontsize=6.5,
                        color="#dbe8fb" if light else MUTED)
        # per row: the smallest model whose best seed wins at least 90% of games
        for i in range(M.shape[0]):
            ok = [j for j in range(len(archs)) if not np.isnan(W[i, j]) and W[i, j] >= 0.9]
            if ok:
                j = min(ok, key=lambda j: P[i, j])
                ax.add_patch(plt.Rectangle((j - 0.47, i - 0.47), 0.94, 0.94, fill=False, ec=YELLOW, lw=2.4))
        # separate hand-made sets from the ladder's
        nh = sum(1 for s in sets.index if not s.startswith("ladder"))
        if 0 < nh < len(sets):
            ax.axhline(nh - 0.5, color="white", lw=4)
        ylab = [f"{set_label(s)}  ({int(sets[s])})" for s in sets.index]
        ax.set_yticks(range(len(sets))); ax.set_yticklabels(ylab)
        xl = []
        for a in archs:
            p = int(agg[agg.arch == a].params.median())
            xl.append(f"{ARCH_LABEL[a]}")
        ax.set_xticks(range(len(archs))); ax.set_xticklabels(xl)
        ax.set_xlabel("model size (hidden neurons); parameter count depends on the inputs")
        ax.set_ylabel("input set (number of inputs)")
        ax.set_title(f"The map, {n}×{n}: board filled (best seed), win rate, and parameter count (p)\n"
                     f"yellow outline = smallest model in the row that wins at least 90% of games",
                     fontsize=10.5, loc="left")
        save(fig, F / f"F8_heatmap_n{n}"); made.append(f"F8_heatmap_n{n}")


def fig_long():
    """Short (map) vs. long training for the input sets without flood fills."""
    df = runs()
    if df.empty:
        return
    for n in [6, 8]:
        d = df[(df.board == n) & (df.method == "es")].copy()
        if d.empty:
            continue
        d["set"] = run_set(d)
        sets = [(base, c) for base, c in [("NO_SEARCH", BLUE), ("CLASSIC", ORANGE)] if (d.set == base + "-long").any()]
        if not sets:
            continue
        fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharex=True)
        for ax, col, title in [(axes[0], "mean_fill", "board filled (mean over 1,000 games)"),
                               (axes[1], "win_rate", "games won")]:
            for base, c in sets:
                for suffix, filled, lab in [("", False, "short: 300 gens, pop 64"), ("-long", True, "long: up to 1,200 gens, pop 128")]:
                    g = d[d.set == base + suffix]
                    if g.empty:
                        continue
                    ax.scatter(g.params, g[col], s=34, facecolor=c if filled else "white", edgecolor=c, lw=1.4,
                               zorder=3, label=f"{set_label(base)} — {lab}")
                    m = g.groupby("params")[col].median()
                    ax.plot(m.index, m.values, color=c, lw=1.6 if filled else 1.0, ls="-" if filled else ":")
            ax.set_xscale("log")
            ax.set_ylim(-0.02, 1.02)
            ax.set_title(title, loc="left", fontsize=10.5)
            ax.set_xlabel("parameters (log scale)")
        # reference: the smallest model *with* flood-fill inputs that wins >= 90%
        ref = d[(d.max_tier >= 2) & (d.win_rate >= 0.9)].sort_values(["params", "win_rate"], ascending=[True, False])
        if len(ref):
            r = ref.iloc[0]
            for ax, col in [(axes[0], "mean_fill"), (axes[1], "win_rate")]:
                ax.scatter(r.params, r[col], marker="*", s=180, color=YELLOW, edgecolor=TEXT, lw=0.6, zorder=6,
                           label=f"smallest winner with flood fills ({int(r.params)} params)")
        axes[0].legend(fontsize=7.8, loc="lower right")
        fig.suptitle(f"Without flood fills, {n}×{n}: longer training rescues 49 inputs, not the classic 6 "
                     f"(dots = seeds, line = median)",
                     x=0.01, ha="left", fontweight="bold", fontsize=11.5)
        fig.tight_layout(rect=(0, 0, 1, 0.985))
        save(fig, F / f"F8b_long_training_n{n}"); made.append(f"F8b_long_training_n{n}")


def fig_exhaustive():
    """Best possible (every lookup table tried) vs. what ES found, for tiny binary input sets."""
    allruns = runs()
    for p in sorted(R.glob("exhaustive_n*.csv")):
        d = pd.read_csv(p)
        n = int(d.board.iloc[0])
        lad = R / f"elimination_n{n}.csv"
        es = pd.read_csv(lad).set_index("size") if lad.exists() else None
        # the same sets trained from scratch in the map (best seed, any model size)
        scratch = {}
        if not allruns.empty:
            m = allruns[(allruns.board == n) & allruns.job_id.astype(str).str.startswith(f"map_n{n}")].copy()
            if len(m):
                m["set"] = run_set(m)
                scratch = m.groupby("set").mean_fill.max().to_dict()
        d = d.sort_values("best_fill")
        fig, ax = plt.subplots(figsize=(9, 0.62 * len(d) + 1.8))
        for i, (_, r) in enumerate(d.iterrows()):
            if r.set.startswith("ladder") and es is not None and int(r.k) in es.index:
                v = es.loc[int(r.k), "fill"]
                ax.plot([v, r.best_fill], [i, i], color=MUTED, lw=1, zorder=2)
                ax.scatter(v, i, s=150, facecolor="none", edgecolor=ORANGE, lw=2, zorder=4,
                           label="ladder (warm-started from the step before)")
                sv = scratch.get(r.set.replace(" ", ""))
                if sv is not None:
                    ax.scatter(sv, i, s=34, marker="D", color=AQUA, zorder=5, edgecolor="white", lw=0.8,
                               label="trained from scratch (best seed)")
            ax.scatter(r.best_fill, i, s=130, color=BLUE, zorder=3, edgecolor="white", lw=1.5,
                       label="best possible (all lookup tables tried)")
            ax.text(r.best_fill + 0.035, i, f"{r.best_fill:.0%} fill" + (f", {r.best_win:.0%} wins" if r.best_win > 0 else ""),
                    va="center", fontsize=8.5, color=TEXT)
        labels = [f"{r.set}\n" + ", ".join(PLAIN.get(f, f) for f in r.inputs.split("|")) for _, r in d.iterrows()]
        ax.set_yticks(range(len(d)), labels, fontsize=8)
        ax.set_xlim(0, 1.15)
        ax.set_ylim(-0.6, len(d) - 0.4)
        ax.set_xlabel("mean share of the board filled, 1,000 test games")
        ax.set_title(f"Tiny yes/no input sets on {n}×{n}: every possible player tried", loc="left")
        h, l = ax.get_legend_handles_labels()
        keep = dict(zip(l, h))
        ax.legend(keep.values(), keep.keys(), loc="lower right", fontsize=8.5)
        fig.tight_layout()
        save(fig, F / f"F7b_exhaustive_n{n}"); made.append(f"F7b_exhaustive_n{n}")


def frontier_table():
    """Smallest model (params) meeting each mastery level, per board."""
    df = runs()
    if df.empty:
        return
    d = df[(df.method == "es") & df.experiment.isin(["E1", "E4", "E3", "E6"])]
    rows = []
    for (n, restrict), x in [((n, r), d[(d.board == n) & ((d.max_tier <= 1) if r == "no_search" else True)])
                             for n in sorted(d.board.unique()) for r in ("any", "no_search")]:
        for col, thr, name in [("mean_fill", 0.5, "fill>=50%"), ("mean_fill", 0.75, "fill>=75%"),
                               ("mean_fill", 0.9, "fill>=90%"), ("win_rate", 0.5, "win>=50%"),
                               ("win_rate", 0.9, "win>=90%")]:
            ok = x[x[col] >= thr].assign(_s=lambda z: -(z.mean_fill + z.win_rate)).sort_values(["params", "n_inputs", "_s"])
            if len(ok):
                r = ok.iloc[0]
                rows.append({"board": n, "inputs_allowed": restrict, "level": name, "params": int(r.params),
                             "bytes": int(r.weight_bytes),
                             "n_inputs": int(r.n_inputs), "arch": r.arch, "run": r.run, "job_id": r.job_id,
                             "fill": r.mean_fill, "win": r.win_rate, "steps_per_food": r.steps_per_food,
                             "max_tier": int(r.max_tier), "features": r.features})
            else:
                rows.append({"board": n, "inputs_allowed": restrict, "level": name, "params": None})
    pd.DataFrame(rows).to_csv(R / "frontier.csv", index=False)


def fig_jump():
    """Fine-grained sizes on one small input set: each seed as a dot, sizes as categories."""
    df = runs()
    if df.empty or "E6" not in set(df.experiment):
        return
    for n in sorted(df[df.experiment == "E6"].board.unique()):
        d = df[(df.experiment == "E6") & (df.board == n)].copy()
        order = d.groupby("arch").params.first().sort_values()
        xs = {a: i for i, a in enumerate(order.index)}
        d["x"] = d.arch.map(xs)
        fig, axes = plt.subplots(1, 2, figsize=(11, 3.9), sharex=True)
        for ax, col, title in [(axes[0], "mean_fill", "board filled"), (axes[1], "win_rate", "games won")]:
            for _, r in d.iterrows():
                c = BLUE if r.win_rate >= 0.85 else (MUTED if r.mean_fill < 0.6 else YELLOW)
                ax.scatter(r.x, r[col], s=46, color=c, edgecolor="white", lw=1, zorder=3)
            ax.plot(range(len(order)), d.groupby("x")[col].max().reindex(range(len(order))).values,
                    color=BLUE, lw=1, alpha=0.5, zorder=2)
            ax.set_ylim(-0.03, 1.05)
            ax.set_title(title, loc="left", fontsize=10.5)
            ax.set_xticks(range(len(order)), [f"{ARCH_LABEL[a]}\n{p}" for a, p in order.items()], fontsize=8)
            ax.set_xlabel("model (hidden neurons) and parameter count")
        from matplotlib.lines import Line2D
        hs = [Line2D([], [], marker="o", ls="", color=c, label=l) for c, l in
              [(BLUE, "wins 85%+ of games"), (YELLOW, "survives a long time, but wins far less"),
               (MUTED, "trapped itself early")]]
        axes[0].legend(handles=hs, fontsize=8, loc="lower right")
        fig.suptitle(f"{n}×{n}, the ladder's {int(d.n_inputs.iloc[0])} inputs: one dot per seed "
                     f"(line = best seed)", x=0.01, ha="left", fontweight="bold", fontsize=11.5)
        fig.tight_layout(rect=(0, 0, 1, 0.97))
        save(fig, F / f"F10_jump_n{n}"); made.append(f"F10_jump_n{n}")


def fig_es_vs_ppo():
    df = runs()
    if df.empty or "E7" not in set(df.experiment):
        return
    d = df[df.experiment == "E7"].copy()
    d["cell"] = d.run.str.split("_", n=1).str[1].str.rsplit("_", n=1).str[0]
    d[["run", "cell", "method", "params", "mean_fill", "win_rate", "steps_per_food"]].to_csv(R / "es_vs_ppo.csv", index=False)
    cells = list(dict.fromkeys(d.cell))
    names = {c: (set_label(c.rsplit("_mlp_", 1)[0]) + f"\n{ARCH_LABEL.get('mlp_' + c.rsplit('_mlp_', 1)[1], '')}, "
                 f"{int(d[d.cell == c].params.iloc[0])} params") if "_mlp_" in c else c for c in cells}
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharex=True)
    for ax, col, title in [(axes[0], "mean_fill", "board filled"), (axes[1], "win_rate", "games won")]:
        for k, (m, c, lab) in enumerate([("es", BLUE, "evolution strategies"), ("ppo", ORANGE, "PPO")]):
            x = d[d.method == m]
            pos = x.cell.map({c_: i for i, c_ in enumerate(cells)}) + (k - 0.5) * 0.3
            ax.scatter(pos, x[col], s=60, color=c, edgecolor="white", lw=1, label=lab, zorder=3)
        ax.set_xticks(range(len(cells)), [names[c] for c in cells], fontsize=8.5)
        ax.set_xlim(-0.6, len(cells) - 0.4)
        ax.set_ylim(-0.03, 1.05)
        ax.set_title(title, loc="left", fontsize=10.5)
    axes[0].legend(fontsize=8.5, loc="lower right")
    fig.suptitle("Same compute budget (2 GPU-minutes per run), 6×6: one dot per seed", x=0.01, ha="left",
                 fontweight="bold", fontsize=11.5)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    save(fig, F / "F11_es_vs_ppo"); made.append("F11_es_vs_ppo")


def fig_distill():
    files = sorted(R.glob("distill_n*.csv"))
    dfs = [pd.read_csv(p) for p in files if p.stat().st_size > 10]
    dfs = [d for d in dfs if len(d)]
    if not dfs:
        return
    d = pd.concat(dfs)
    d["label"] = d.apply(lambda r: f"{r.board}×{r.board} {r.set} {ARCH_LABEL.get(r.arch, r.arch)} ({r.params}p)", axis=1)
    d = d.sort_values(["board", "params"])
    fig, ax = plt.subplots(figsize=(8, 0.5 * len(d) + 1.5))
    y = np.arange(len(d))
    ax.hlines(y, d.scratch_fill, d.distill_fill, color=GRID, lw=3)
    ax.scatter(d.scratch_fill, y, color=MUTED, s=50, label="trained alone", zorder=3)
    ax.scatter(d.distill_fill, y, color=BLUE, s=50, label="copying the teacher", zorder=3)
    ax.set_yticks(y); ax.set_yticklabels(d.label, fontsize=9)
    ax.set_xlim(0, 1.02); ax.set_xlabel("mean fill")
    ax.set_title("Teacher and student: does imitation rescue models that failed alone?")
    ax.legend(loc="lower right")
    save(fig, F / "F13_distill"); made.append("F13_distill")


def fig_human():
    if not have("human_baseline.csv"):
        return
    h = pd.read_csv(R / "human_baseline.csv")
    df = runs()
    if df.empty:
        return
    rows = []
    for n, g in h.groupby("board"):
        hf = g.fill.mean()
        d = df[(df.board == n) & (df.method == "es")]
        beat = d[d.mean_fill > hf].sort_values("params")
        rows.append({"board": n, "human_fill": hf, "human_games": len(g),
                     "smallest_beating_params": int(beat.params.iloc[0]) if len(beat) else None,
                     "smallest_beating_run": beat.run.iloc[0] if len(beat) else None})
    pd.DataFrame(rows).to_csv(R / "human_vs_ai.csv", index=False)
    fig, ax = plt.subplots(figsize=(7, 3.6))
    for i, r in enumerate(rows):
        ax.bar(i - 0.2, r["human_fill"], 0.38, color=ORANGE, label="me" if i == 0 else None)
        d = df[(df.board == r["board"]) & (df.method == "es")]
        ax.bar(i + 0.2, d.mean_fill.max(), 0.38, color=BLUE, label="best tiny AI" if i == 0 else None)
        if r["smallest_beating_params"]:
            ax.text(i + 0.2, d.mean_fill.max() + 0.02, f"beats me from\n{r['smallest_beating_params']} params",
                    ha="center", fontsize=8.5)
    ax.set_xticks(range(len(rows))); ax.set_xticklabels([f"{r['board']}×{r['board']}" for r in rows])
    ax.set_ylim(0, 1.15); ax.set_ylabel("mean fill"); ax.legend()
    ax.set_title("Me vs. the tiny AI (same evaluation seeds)")
    save(fig, F / "F9_human"); made.append("F9_human")


if __name__ == "__main__":
    setup()
    for f in [fig_throughput, fig_thermal, fig_baselines, fig_curves, fig_importance, fig_remove_retrain, fig_gated,
              fig_ladder, fig_exhaustive, fig_heatmap, fig_long, frontier_table, fig_jump, fig_es_vs_ppo, fig_distill, fig_human]:
        try:
            f()
        except Exception as e:  # keep going; report
            print(f"[make_figures] {f.__name__} failed: {type(e).__name__}: {e}")
    print("made:", ", ".join(made))
