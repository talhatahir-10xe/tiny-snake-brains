"""All experiments, as idempotent steps. Run one with:  python -m snakelab.experiments <STEP>

Each step skips work that's already recorded in results/, and resumes
half-finished training from checkpoints/. The queue (scripts/run_queue.py) runs
the steps in priority order, each in its own process.
"""
from __future__ import annotations

import json
import os
import sys
import time

import pandas as pd
import torch

from .es import ESConfig
from .evaluate import evaluate_baseline, evaluate_policy
from .feature_spec import FEATURE_NAMES, GROUPS, NAMED_SETS, TIER
from .importance import scramble_importance
from .models import LADDER, RunSpec
from .runner import (RESULTS, append_runs, deadline_passed, job_done, load_job, load_policy, run_es_job,
                     run_row)
from .safety import get_guard, ROOT as ROOT_DIR

DEV = "cuda" if torch.cuda.is_available() else "cpu"


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def es_cfg(n, **kw):
    base = {6: dict(pop=128, episodes=4, max_gens=400, max_busy_minutes=15),
            8: dict(pop=128, episodes=4, max_gens=600, max_busy_minutes=45),  # 30 -> 45 at 10:25 (still climbing)
            10: dict(pop=96, episodes=4, max_gens=600, max_busy_minutes=35)}[n]
    base.update(kw)
    if os.environ.get("SNAKE_SMOKE"):
        base.update(pop=16, max_gens=12, val_every=4, val_games=32, eval_games=64)
    return ESConfig(**base)


def score(m):
    return m["mean_fill"] + m["win_rate"]


# ---------------------------------------------------------------------------
# E0: baselines (the arena benchmark is scripts/benchmark_arena.py)
# ---------------------------------------------------------------------------
def E0():
    out = RESULTS / "baselines.csv"
    if out.exists():
        return
    guard = get_guard()
    rows = []
    for n in [6, 8, 10, 12]:
        for name in ["random", "greedy", "hamiltonian"]:
            guard.tick()
            m, _ = evaluate_baseline(name, n, DEV, count=50 if os.environ.get("SNAKE_SMOKE") else 1000)
            m.update({"board": n, "policy": name})
            rows.append(m)
            log(f"E0 baseline {name:11s} N={n:2d} fill {m['mean_fill']:.3f} win {m['win_rate']:.3f} "
                f"steps/food {m['steps_per_food']:.1f}")
    pd.DataFrame(rows).to_csv(out, index=False)


# ---------------------------------------------------------------------------
# Core job per board: E1 reference + E4 "ALL" row + E2 remove-and-retrain + E2 gated
# ---------------------------------------------------------------------------
def core_runs(n):
    runs = []
    archs = LADDER if n <= 8 else ["linear", "mlp_h4", "mlp_h16", "mlp_h64"]
    seeds = range(3) if n <= 6 else range(2)
    side_seeds = range(2) if n <= 6 else range(1)
    for a in archs:
        for s in seeds:
            runs.append(RunSpec(f"ALL_{a}_s{s}", a, "ALL", seed=s))
    if n <= 8:
        for g in GROUPS:
            for s in side_seeds:
                runs.append(RunSpec(f"minus-{g}_mlp_h32_s{s}", "mlp_h32",
                                    [f for f in FEATURE_NAMES if f not in GROUPS[g]], seed=s))
        for lam in [0.1, 0.3, 1.0]:
            for s in side_seeds:
                runs.append(RunSpec(f"gated-{lam}_mlp_h32_s{s}", "mlp_h32", "ALL", seed=s, gated=True,
                                    gate_penalty=lam))
    return runs


def exp_of_core(spec):
    if spec.name.startswith("minus-"):
        return "E2-remove"
    if spec.name.startswith("gated-"):
        return "E2-gated"
    return "E1" if spec.arch == "mlp_h64" else "E4"


def CORE(n):
    run_es_job(f"core_n{n}", n, core_runs(n), es_cfg(n), experiment_of=exp_of_core, log=log)


def best_run(job_id, prefix):
    j = load_job(job_id)
    cands = {k: v for k, v in j["runs"].items() if k.startswith(prefix)}
    return max(cands.items(), key=lambda kv: score(kv[1]["metrics"]))[0]


# ---------------------------------------------------------------------------
# E2: scramble importance on the reference models
# ---------------------------------------------------------------------------
def SCRAMBLE(n):
    out = RESULTS / f"importance_scramble_n{n}.csv"
    if out.exists() or not job_done(f"core_n{n}"):
        return
    guard = get_guard()
    rows = []
    seeds = range(3) if n <= 6 else range(2)
    for s in seeds:
        for rep in range(2):
            guard.tick()
            pol = load_policy(f"core_n{n}", f"ALL_mlp_h64_s{s}")
            res = scramble_importance(pol, n, DEV, games=40 if os.environ.get("SNAKE_SMOKE") else 500,
                                      seed=100 * s + rep)
            for r in res:
                r.update({"board": n, "model": pol.name, "rep": rep})
            rows += res
            log(f"E2 scramble N={n} {pol.name} rep {rep}: base score {res[0]['score']:.3f}")
    pd.DataFrame(rows).to_csv(out, index=False)


def SCRAMBLE_NOSEARCH(n):
    """Which inputs stand in for the flood fill? Scramble importance on the long-trained no-search models."""
    out = RESULTS / f"importance_scramble_nosearch_n{n}.csv"
    if out.exists() or not job_done(f"nosearch_long_n{n}"):
        return
    guard = get_guard()
    df = pd.read_csv(RESULTS / "runs.csv")
    df = df[df.job_id == f"nosearch_long_n{n}"].assign(score=lambda d: d.mean_fill + d.win_rate)
    picks = [df[df.arch == a].sort_values("score").iloc[-1].run for a in ["linear", "mlp_h16"] if (df.arch == a).any()]
    rows = []
    for name in picks:
        for rep in range(2):
            guard.tick()
            pol = load_policy(f"nosearch_long_n{n}", name)
            res = scramble_importance(pol, n, DEV, games=500, seed=300 + rep)
            for r in res:
                r.update({"board": n, "model": pol.name, "rep": rep})
            rows += res
            log(f"E2 scramble (no search) N={n} {pol.name} rep {rep}: base score {res[0]['score']:.3f}")
    pd.DataFrame(rows).to_csv(out, index=False)


# ---------------------------------------------------------------------------
# E3: elimination ladder
# ---------------------------------------------------------------------------
LADDER_SIZES = [24, 16, 10, 6, 4, 3, 2, 1]
LADDER_SIZES_BIG = [16, 6, 3, 1]  # 8x8: fewer, larger steps (time budget)


def LADDER_EXP(n):
    out = RESULTS / f"elimination_n{n}.csv"
    state_p = RESULTS / f"elimination_n{n}_state.json"
    if out.exists() or not job_done(f"core_n{n}"):
        return
    guard = get_guard()
    if state_p.exists():
        st = json.loads(state_p.read_text())
    else:
        start = best_run(f"core_n{n}", "ALL_mlp_h32_")
        m = load_job(f"core_n{n}")["runs"][start]["metrics"]
        st = {"current": ["core_n" + str(n), start], "steps": [
            {"size": 55, "features": FEATURE_NAMES, "job": f"core_n{n}", "best": start,
             "fill": m["mean_fill"], "win": m["win_rate"], "score": score(m), "removed": []}]}
        state_p.write_text(json.dumps(st, indent=1))
    cfg_kw = {6: dict(max_gens=150, max_busy_minutes=3), 8: dict(max_gens=200, max_busy_minutes=6)}[n]
    for size in (LADDER_SIZES if n <= 6 else LADDER_SIZES_BIG):
        if any(s["size"] == size for s in st["steps"]):
            continue
        if deadline_passed():
            return
        cur = load_policy(*st["current"])
        guard.tick()
        imp = scramble_importance(cur, n, DEV, games=40 if os.environ.get("SNAKE_SMOKE") else 300,
                                  seed=size, per_group=False)
        ranked = sorted([r for r in imp if r["kind"] == "feature"], key=lambda r: r["drop_score"], reverse=True)
        keep = [r["name"] for r in ranked[:size]]
        keep = [f for f in FEATURE_NAMES if f in keep]
        removed = [r["name"] for r in ranked[size:]]
        job_id = f"ladder_n{n}_k{size}"
        runs = [RunSpec(f"k{size}_mlp_h32_s{s}", "mlp_h32", keep, seed=s) for s in range(2)]
        summ = run_es_job(job_id, n, runs, es_cfg(n, **cfg_kw), experiment_of=lambda s: "E3",
                          init=[cur, cur], log=log)
        if summ is None:
            return
        best = max(summ["runs"].items(), key=lambda kv: score(kv[1]["metrics"]))
        m = best[1]["metrics"]
        st["steps"].append({"size": size, "features": keep, "job": job_id, "best": best[0], "fill": m["mean_fill"],
                            "win": m["win_rate"], "score": score(m), "removed": removed,
                            "mean_score_seeds": sum(score(v["metrics"]) for v in summ["runs"].values()) / len(runs)})
        st["current"] = [job_id, best[0]]
        state_p.write_text(json.dumps(st, indent=1))
        log(f"E3 ladder N={n} k={size}: fill {m['mean_fill']:.3f} win {m['win_rate']:.3f}  kept {keep}")
    rows = [{"board": n, "size": s["size"], "fill": s["fill"], "win": s["win"], "score": s["score"],
             "mean_score_seeds": s.get("mean_score_seeds", s["score"]), "features": "|".join(s["features"]),
             "removed_at_step": "|".join(s["removed"])} for s in st["steps"]]
    pd.DataFrame(rows).to_csv(out, index=False)


def ladder_set(n, size):
    st = json.loads((RESULTS / f"elimination_n{n}_state.json").read_text())
    for s in st["steps"]:
        if s["size"] == size:
            return s["features"]
    return None


# ---------------------------------------------------------------------------
# E4: the map (input sets x model sizes), trained from scratch
# ---------------------------------------------------------------------------
E4_SIZES = [16, 10, 6, 4, 3, 2, 1]


def E4_sets(n):
    sets = {"NO_SEARCH": NAMED_SETS["NO_SEARCH"], "CLASSIC": NAMED_SETS["CLASSIC"]}
    if (RESULTS / f"elimination_n{n}_state.json").exists():
        for k in (E4_SIZES if n <= 6 else LADDER_SIZES_BIG):
            f = ladder_set(n, k)
            if f:
                sets[f"ladder{k}"] = f
    return sets


def MAP(n):
    """Every input set x every model size x seeds. Sets that don't need the flood fill are
    packed into one GPU job (nearly free: that path is launch-bound), search sets into another."""
    if not job_done(f"core_n{n}"):
        return
    seeds = range(2)
    sets = E4_sets(n)
    groups = {"cheap": {k: v for k, v in sets.items() if not any(TIER[f] == 2 for f in v)},
              "search": {k: v for k, v in sets.items() if any(TIER[f] == 2 for f in v)}}
    for gname, gsets in groups.items():
        if deadline_passed() or not gsets:
            continue
        runs = [RunSpec(f"{name}_{a}_s{s}", a, feats, seed=s) for name, feats in gsets.items()
                for a in LADDER for s in seeds]
        log(f"E4 N={n} {gname} job: sets {list(gsets)}")
        # population 64 (enough for models this small) keeps the flood-fill job affordable
        cfg = es_cfg(n, pop=64, max_gens=300, max_busy_minutes={"cheap": 10, "search": 24}[gname] * (1 if n <= 6 else 1.6))
        run_es_job(f"map_n{n}_{gname}", n, runs, cfg, experiment_of=lambda s: "E4", log=log)


# ---------------------------------------------------------------------------
# E6: sudden jump? fine steps in hidden size for the smallest mastered input set
# ---------------------------------------------------------------------------
def smallest_mastered_set(n):
    df = pd.read_csv(RESULTS / "runs.csv")
    df = df[(df.board == n) & (df.experiment.isin(["E4", "E1"])) & (df.method == "es")]
    for thr_col, thr in [("win_rate", 0.9), ("mean_fill", 0.9), ("mean_fill", 0.75), ("mean_fill", 0.5)]:
        ok = df[df[thr_col] >= thr]
        if len(ok):
            r = ok.sort_values(["n_inputs", "params"]).iloc[0]
            return r["features"].split("|"), f"{thr_col}>={thr}"
    return NAMED_SETS["CLASSIC"], "none"


def JUMP(n):
    job_id = f"jump_n{n}"
    if job_done(job_id):
        return
    feats, crit = smallest_mastered_set(n)
    log(f"E6 N={n}: smallest set meeting {crit}: {feats}")
    runs = [RunSpec(f"jump_h{h}_s{s}", f"mlp_h{h}", feats, seed=s)
            for h in [1, 2, 3, 4, 5, 6, 8, 12, 16, 24] for s in range(3)]
    runs += [RunSpec(f"jump_linear_s{s}", "linear", feats, seed=s) for s in range(3)]
    run_es_job(job_id, n, runs, es_cfg(n), experiment_of=lambda s: "E6", log=log)


# ---------------------------------------------------------------------------
def BENCH():
    import subprocess
    out = RESULTS / "arena_benchmark.csv"
    if out.exists() and "impl" in out.read_text().splitlines()[0]:
        return
    subprocess.run([sys.executable, str(ROOT_DIR / "scripts" / "benchmark_arena.py"), "--out", str(out)], check=True)


STEPS = {
    "BENCH": BENCH,
    "E0": E0,
    "CORE6": lambda: CORE(6), "SCRAMBLE6": lambda: SCRAMBLE(6), "LADDER6": lambda: LADDER_EXP(6),
    "MAP6": lambda: MAP(6),
    "CORE8": lambda: CORE(8), "SCRAMBLE8": lambda: SCRAMBLE(8), "LADDER8": lambda: LADDER_EXP(8),
    "MAP8": lambda: MAP(8),
    "JUMP6": lambda: JUMP(6),
    "CLASSIC6": lambda: CLASSIC_LONG(6),
    "TRANSFER8": lambda: TRANSFER(8),
    "SCRAMBLE6_NS": lambda: SCRAMBLE_NOSEARCH(6),
    "CORE10": lambda: CORE(10), "SCRAMBLE10": lambda: SCRAMBLE(10),
    "JUMP8": lambda: JUMP(8),
    "EXHAUST6": lambda: EXHAUST(6), "EXHAUST8": lambda: EXHAUST(8),
    "EXHAUST6_ALL": lambda: EXHAUST_ALL(6), "EXHAUST8_ALL": lambda: EXHAUST_ALL(8),
    "NOSEARCH6": lambda: NOSEARCH_LONG(6), "NOSEARCH8": lambda: NOSEARCH_LONG(8),
}


def EXHAUST(n):
    """Every possible policy for tiny binary input sets (the true optimum for those inputs)."""
    from .exhaustive import exhaustive, describe
    from .feature_spec import PLAIN
    out = RESULTS / f"exhaustive_n{n}.csv"
    if out.exists():
        return
    get_guard()
    sets = {"danger only": ["danger_F", "danger_L", "danger_R"],
            "food only": ["food_is_F", "food_is_L", "food_is_R"],
            "tail reach only": ["tail_reach_F", "tail_reach_L", "tail_reach_R"]}
    if (RESULTS / f"elimination_n{n}_state.json").exists():
        for k in (3, 2, 1):
            f = ladder_set(n, k)
            if f:
                sets[f"ladder {k}"] = f
    rows, detail = [], {}
    for name, names in sets.items():
        if deadline_passed():
            break
        t0 = time.time()
        res = exhaustive(n, names, DEV, train_games=8 if os.environ.get("SNAKE_SMOKE") else 32)
        b = res[0]
        log(f"EXHAUST N={n} {name} {names}: {b['policies_tried']} policies, best eval fill {b['eval_fill']:.3f} "
            f"win {b['eval_win']:.3f} ({time.time() - t0:.0f}s)")
        rows.append({"board": n, "set": name, "inputs": "|".join(names), "k": len(names),
                     "policies_tried": b["policies_tried"], "best_fill": b["eval_fill"], "best_win": b["eval_win"],
                     "train_fill": b["train_fill"], "table": "".join(map(str, b["table"]))})
        detail[name] = {"inputs": names, "top": res, "rules": describe(names, b["table"], PLAIN)}
    (RESULTS / f"exhaustive_n{n}.json").write_text(json.dumps(detail, indent=1))
    pd.DataFrame(rows).to_csv(out, index=False)


def EXHAUST_ALL(n, ks=(2, 3)):
    """Best possible player with ANY k of the 9 binary non-view inputs (danger, food direction,
    tail reachability): every subset x every lookup table."""
    from .exhaustive import best_subsets, describe
    from .feature_spec import PLAIN
    out = RESULTS / f"exhaustive_subsets_n{n}.json"
    if out.exists():
        return
    get_guard()
    pool = [f"{g}_{d}" for g in ("danger", "food_is", "tail_reach") for d in ("F", "L", "R")]
    res = {}
    for k in ks:
        t0 = time.time()
        per, final = best_subsets(n, pool, k, DEV, log=log, stop=deadline_passed)
        b = final[0]
        log(f"EXHAUST-ALL N={n} k={k}: {len(per)} subsets x {3 ** (2 ** k)} tables; best {b['inputs']} "
            f"eval fill {b['eval_fill']:.3f} win {b['eval_win']:.3f} ({time.time() - t0:.0f}s)")
        res[k] = {"per_subset": per, "top": final, "best_rules": describe(b["inputs"], b["table"], PLAIN)}
        pd.DataFrame(per).assign(board=n, k=k).to_csv(RESULTS / f"exhaustive_subsets_n{n}_k{k}.csv", index=False)
    out.write_text(json.dumps(res, indent=1))


def NOSEARCH_LONG(n):
    """The core question: can the network learn the planning the flood fills do for it?
    The map's 300 generations were still climbing for the no-search set, so train it longer."""
    if not job_done(f"map_n{n}_cheap") or job_done(f"nosearch_long_n{n}"):
        return
    feats = NAMED_SETS["NO_SEARCH"]
    runs = [RunSpec(f"NO_SEARCH-long_{a}_s{s}", a, feats, seed=s)
            for a in ["linear", "mlp_h8", "mlp_h16", "mlp_h32", "mlp_h64"] for s in range(3)]
    cfg = es_cfg(n, pop=128, max_gens=1200, max_busy_minutes=20 if n <= 6 else 30)
    run_es_job(f"nosearch_long_n{n}", n, runs, cfg, experiment_of=lambda s: "E4", log=log)


def CLASSIC_LONG(n):
    """Same long budget for the classic 6 inputs: is their plateau an information limit or under-training?"""
    if not job_done(f"map_n{n}_cheap") or job_done(f"classic_long_n{n}"):
        return
    feats = NAMED_SETS["CLASSIC"]
    runs = [RunSpec(f"CLASSIC-long_{a}_s{s}", a, feats, seed=s)
            for a in ["linear", "mlp_h8", "mlp_h16", "mlp_h32", "mlp_h64"] for s in range(3)]
    cfg = es_cfg(n, pop=128, max_gens=1200, max_busy_minutes=15)
    run_es_job(f"classic_long_n{n}", n, runs, cfg, experiment_of=lambda s: "E4", log=log)


def TRANSFER(n, src=6):
    """Does the small-board recipe carry over? Train the input sets the 6x6 ladder found
    (10 and 6 inputs, flood fills included) from scratch on a bigger board, with tiny models."""
    job_id = f"transfer_n{n}"
    if job_done(job_id) or not job_done(f"map_n{src}_search"):
        return
    runs_src = json.loads((RESULTS / "jobs" / f"map_n{src}_search.json").read_text())["runs"]
    sets = {f"ladder{k}from{src}": runs_src[f"ladder{k}_linear_s0"]["features"] for k in (10, 6)}
    runs = []
    for name, feats in sets.items():
        archs = ["linear", "mlp_h2", "mlp_h4", "mlp_h8"] if "ladder10" in name else ["mlp_h4", "mlp_h8"]
        runs += [RunSpec(f"{name}_{a}_s{s_}", a, feats, seed=s_) for a in archs for s_ in range(2)]
    log(f"TRANSFER N={n}: {len(runs)} runs on sets {list(sets)}")
    run_es_job(job_id, n, runs, es_cfg(n, max_busy_minutes=30), experiment_of=lambda s_: "E4", log=log)


def _script(name):
    import importlib.util
    spec = importlib.util.spec_from_file_location(name, ROOT_DIR / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def E8(boards):
    """Inside the smallest winner (scripts/e8_inside.py), as a guarded queue step."""
    get_guard()  # enables the thermal pacer inside rollouts
    mf = _script("make_figures")
    mf.setup()
    mf.frontier_table()
    _script("e8_inside").main(boards)


def main():
    # GPU jobs need no CPU threads; torch's default (one per core) only heats the CPU
    torch.set_num_threads(2)
    step = sys.argv[1]
    if step.startswith("E8"):
        return E8([int(x) for x in step.split("_")[1:] if x.isdigit()] or [6])
    if step in ("E7", "E7_6"):
        from .experiments_extra import E7
        return E7(6)
    if step.startswith("E9"):
        from .experiments_extra import E9
        return E9(int(step.split("_")[1]) if "_" in step else 6)
    STEPS[step]()


if __name__ == "__main__":
    main()
