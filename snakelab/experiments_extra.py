"""E7 (evolution vs PPO) and E9 (teacher and student)."""
from __future__ import annotations

import csv
import json
import os

import pandas as pd

from .es import ESConfig
from .evaluate import evaluate_policy
from .experiments import DEV, best_run, log, score, ladder_set
from .feature_spec import NAMED_SETS, FEATURE_NAMES
from .models import RunSpec
from .ppo import PPOConfig, train_ppo
from .runner import (CKPT, RESULTS, append_runs, deadline_passed, job_done, load_job, load_policy, run_es_job,
                     run_row, save_policy)

SMOKE = bool(os.environ.get("SNAKE_SMOKE"))


def _mark_done(job_id, summary):
    (RESULTS / "jobs").mkdir(parents=True, exist_ok=True)
    (RESULTS / "jobs" / f"{job_id}.json").write_text(json.dumps(summary, indent=1))


def E7(n=6):
    if not job_done(f"core_n{n}"):
        return
    small = ladder_set(n, 6) if (RESULTS / f"elimination_n{n}_state.json").exists() else NAMED_SETS["CLASSIC"]
    cells = [("CLASSIC", NAMED_SETS["CLASSIC"], "mlp_h8"), ("ladder6", small or NAMED_SETS["CLASSIC"], "mlp_h16"),
             ("ALL", FEATURE_NAMES, "mlp_h32")]
    budget = 0.3 if SMOKE else 3.0
    for cname, feats, arch in cells:
        for seed in range(2):
            if deadline_passed():
                return
            tag = f"{cname}_{arch}_s{seed}"
            # ES: one run alone with the same wall-clock budget
            cfg = ESConfig(pop=256 if not SMOKE else 16, episodes=4, max_gens=10 ** 6, max_busy_minutes=budget,
                           val_every=10, early_stop_score=9.0, eval_games=64 if SMOKE else 1000)
            run_es_job(f"e7_es_{n}_{tag}", n, [RunSpec(f"es_{tag}", arch, feats, seed=seed)], cfg,
                       experiment_of=lambda s: "E7", log=log)
            # PPO
            job_id = f"e7_ppo_{n}_{tag}"
            if job_done(job_id):
                continue
            log(f"E7 PPO {tag}")
            pcfg = PPOConfig(seed=seed, max_busy_minutes=budget, envs=128 if SMOKE else 1024)
            pol_net, hist, busy = train_ppo(n, feats, arch, pcfg, device=DEV, ckpt_path=CKPT / f"{job_id}.pt", log=log)
            pol = pol_net.tiny(f"ppo_{tag}", list(feats), {"seed": seed, "arch": arch, "board": n})
            m, _ = evaluate_policy(pol, n, DEV, count=64 if SMOKE else 1000)
            pol.meta["eval"] = m
            save_policy(job_id, pol)
            append_runs([run_row("E7", job_id, n, None, pol, m, "ppo", {"busy_s": round(busy, 1),
                                                                         "gens": len(hist)})])
            (RESULTS / "curves").mkdir(exist_ok=True)
            pd.DataFrame(hist).to_csv(RESULTS / "curves" / f"{job_id}.csv", index=False)
            _mark_done(job_id, {"metrics": m, "busy_s": busy})
            log(f"E7 PPO {tag}: fill {m['mean_fill']:.3f} win {m['win_rate']:.3f}")


def E9(n=6):
    from .distill import dagger
    out = RESULTS / f"distill_n{n}.csv"
    if out.exists() or not job_done(f"core_n{n}"):
        return
    tname = best_run(f"core_n{n}", "ALL_mlp_h64_")
    teacher = load_policy(f"core_n{n}", tname)
    tscore = score(load_job(f"core_n{n}")["runs"][tname]["metrics"])
    df = pd.read_csv(RESULTS / "runs.csv")
    df = df[(df.board == n) & (df.experiment == "E4") & df.job_id.str.startswith(f"map_n{n}_")]
    df = df.assign(score=df.mean_fill + df.win_rate, set=df.run.str.split("_").str[0])
    cands = []
    for (set_name, arch), g in df.groupby(["set", "arch"]):
        if arch not in ("mlp_h4", "mlp_h8", "mlp_h16") or set_name == "NO_SEARCH":
            continue
        best = g.sort_values("score").iloc[-1]
        if best.score < tscore - 0.1:
            cands.append((best.params, set_name, arch, best))
    cands = sorted(cands, key=lambda c: c[0])[:6]
    log(f"E9 N={n}: teacher {tname} score {tscore:.3f}; {len(cands)} students that failed alone")
    rows, runrows = [], []
    for params, set_name, arch, scratch in cands:
        if deadline_passed():
            break
        feats = scratch.features.split("|")
        stu, hist = dagger(n, teacher, feats, arch, device=DEV, rounds=2 if SMOKE else 8,
                           games=64 if SMOKE else 512, log=log)
        pol = stu.tiny(f"distill_{set_name}_{arch}", feats, {"arch": arch, "board": n, "teacher": tname})
        m, _ = evaluate_policy(pol, n, DEV, count=64 if SMOKE else 1000)
        save_policy(f"distill_n{n}", pol)
        runrows.append(run_row("E9", f"distill_n{n}", n, None, pol, m, "distill"))
        rows.append({"board": n, "set": set_name, "arch": arch, "params": pol.param_count, "n_inputs": len(feats),
                     "scratch_fill": scratch.mean_fill, "scratch_win": scratch.win_rate,
                     "distill_fill": m["mean_fill"], "distill_win": m["win_rate"],
                     "teacher_fill": load_job(f"core_n{n}")["runs"][tname]["metrics"]["mean_fill"],
                     "teacher_win": load_job(f"core_n{n}")["runs"][tname]["metrics"]["win_rate"],
                     "final_agree": hist[-1]["agree"]})
        log(f"E9 {set_name} {arch}: scratch fill {scratch.mean_fill:.3f} -> distilled {m['mean_fill']:.3f}")
    append_runs(runrows)
    pd.DataFrame(rows).to_csv(out, index=False)
