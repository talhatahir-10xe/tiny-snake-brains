"""Resumable experiment jobs: train, evaluate, record, never lose more than a few minutes.

Layout on disk:
  checkpoints/<job_id>.pt                 in-progress training state (deleted when done)
  checkpoints/best/<job_id>/<run>.pt      final small models (kept, committed)
  results/jobs/<job_id>.json              "done" marker + summary
  results/runs.csv                        one row per trained run
  results/curves/<job_id>.csv             validation learning curves
"""
from __future__ import annotations

import csv
import json
import os
import time
from pathlib import Path

import torch

from .es import ESJob, ESConfig
from .models import TinyPolicy
from .feature_spec import TIER
from .safety import ROOT, get_guard

# SNAKE_OUT redirects all outputs (used for quick end-to-end dry runs).
_OUT = Path(os.environ["SNAKE_OUT"]) if os.environ.get("SNAKE_OUT") else ROOT
RESULTS = _OUT / "results"
CKPT = _OUT / "checkpoints"
RUN_FIELDS = ["experiment", "job_id", "run", "board", "method", "arch", "n_inputs", "params", "weight_bytes",
              "max_tier", "seed", "gated", "gate_penalty", "gens", "busy_s", "truncated",
              "win_rate", "mean_fill", "median_length", "mean_length", "mean_steps", "steps_per_food",
              "death_wall", "death_self", "death_starve", "features", "timestamp"]


def deadline_passed():
    d = os.environ.get("SNAKE_DEADLINE")
    return bool(d) and time.time() > float(d)


def minutes_left():
    d = os.environ.get("SNAKE_DEADLINE")
    return (float(d) - time.time()) / 60 if d else 1e9


def job_done(job_id):
    return (RESULTS / "jobs" / f"{job_id}.json").exists()


def append_runs(rows):
    path = RESULTS / "runs.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists()
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=RUN_FIELDS, extrasaction="ignore")
        if new:
            w.writeheader()
        for r in rows:
            w.writerow(r)


def save_policy(job_id, pol: TinyPolicy):
    p = CKPT / "best" / job_id / f"{pol.name}.pt"
    p.parent.mkdir(parents=True, exist_ok=True)
    torch.save(pol.to_dict(), p)
    return p


def load_policy(job_id, run_name):
    p = CKPT / "best" / job_id / f"{run_name}.pt"
    return TinyPolicy.from_dict(torch.load(p, map_location="cpu", weights_only=False))


def load_job(job_id):
    return json.loads((RESULTS / "jobs" / f"{job_id}.json").read_text())


def run_row(experiment, job_id, n, spec_or_pol, pol, m, method, extra=None):
    row = {"experiment": experiment, "job_id": job_id, "run": pol.name, "board": n, "method": method,
           "arch": pol.arch, "n_inputs": len(pol.features), "params": pol.param_count,
           "weight_bytes": pol.weight_bytes, "max_tier": max([TIER[f] for f in pol.features], default=-1),
           "seed": pol.meta.get("seed", 0), "gated": pol.meta.get("gated", False),
           "gate_penalty": pol.meta.get("gate_penalty", 0.0), "features": "|".join(pol.features),
           "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")}
    row.update(m)
    row.update(extra or {})
    return row


def run_es_job(job_id, n, runs, cfg: ESConfig, experiment_of=None, device="cuda", init=None, log=print):
    """Train (or resume) a batched ES job; evaluate; record. Returns the job summary."""
    if job_done(job_id):
        return load_job(job_id)
    if deadline_passed():
        log(f"[runner] deadline passed; skipping {job_id}")
        return None
    guard = get_guard()
    guard.context = job_id
    left = minutes_left()
    if left < cfg.max_busy_minutes * 1.6:  # leave room for breaks/throttle
        cfg.max_busy_minutes = max(1.0, left / 1.6)
    log(f"[runner] job {job_id}: board {n}, {len(runs)} runs, up to {cfg.max_gens} generations "
        f"/ {cfg.max_busy_minutes:.0f} busy-min ({guard.status()})")
    job = ESJob(n, runs, cfg, device=device, ckpt_path=CKPT / f"{job_id}.pt", init_thetas=init, log=log)
    t0 = time.time()
    job.train(guard)
    truncated = job.gen < cfg.max_gens and not bool((job.best_score >= cfg.early_stop_score).all())
    log(f"[runner] {job_id}: trained {job.gen} generations, {job.busy / 60:.1f} busy-min; final evaluation...")
    guard.tick(None)
    metrics = job.final_eval()
    pols = job.final_policies()
    rows = []
    summary = {"job_id": job_id, "board": n, "gens": job.gen, "busy_s": job.busy, "wall_s": time.time() - t0,
               "cfg": cfg.__dict__, "runs": {}}
    for spec, pol, m in zip(runs, pols, metrics):
        pol.meta.update({"gate_penalty": spec.gate_penalty, "board": n, "job_id": job_id, "eval": m})
        save_policy(job_id, pol)
        exp = experiment_of(spec) if experiment_of else job_id.split("_")[0]
        rows.append(run_row(exp, job_id, n, spec, pol, m, "es",
                            {"gens": job.gen, "busy_s": round(job.busy, 1), "truncated": truncated}))
        summary["runs"][spec.name] = {"experiment": exp, "metrics": m, "params": pol.param_count,
                                      "features": pol.features, "arch": pol.arch}
    append_runs(rows)
    # Learning curves
    cdir = RESULTS / "curves"
    cdir.mkdir(parents=True, exist_ok=True)
    with open(cdir / f"{job_id}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["gen", "busy_s", "run", "val_fill", "val_win"])
        for h in job.history:
            for i, spec in enumerate(runs):
                w.writerow([h["gen"], h["busy_s"], spec.name, round(h["val_fill"][i], 4), round(h["val_win"][i], 4)])
    (RESULTS / "jobs").mkdir(parents=True, exist_ok=True)
    (RESULTS / "jobs" / f"{job_id}.json").write_text(json.dumps(summary, indent=1))
    (CKPT / f"{job_id}.pt").unlink(missing_ok=True)
    for p in CKPT.glob(f"{job_id}.2*.pt"):
        p.unlink(missing_ok=True)
    best = max(summary["runs"].items(), key=lambda kv: kv[1]["metrics"]["mean_fill"] + kv[1]["metrics"]["win_rate"])
    log(f"[runner] {job_id} done. best: {best[0]} fill {best[1]['metrics']['mean_fill']:.3f} "
        f"win {best[1]['metrics']['win_rate']:.3f}")
    return summary


def run_set(df):
    """Input-set name of each row of a runs table: run names are ``{set}_{arch}_s{seed}``
    (arch itself may contain underscores, e.g. ``mlp_h32``)."""
    return df.apply(lambda r: r.run[: -len(f"_{r.arch}_s{int(r.seed)}")]
                    if r.run.endswith(f"_{r.arch}_s{int(r.seed)}") else r.run, axis=1)
