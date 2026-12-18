"""Evolution strategies for many tiny models at once.

OpenAI-style ES: for each run, sample P/2 noise vectors, evaluate theta +/- sigma*eps
(antithetic pairs), turn fitness into centred ranks, estimate the gradient as
sum(rank_i * eps_i) / (P * sigma), and take an Adam step on the mean theta.

All runs in a job share one batched arena: R runs x P members x K episodes are
simulated together. Members of one run see the same K game seeds in a given
generation (common random numbers), which makes the comparison between them
fairer and the gradient less noisy.

Fitness of one game = fill fraction + 1.0 x won (as in the brief), minus an
optional gate penalty for gated runs.
"""
from __future__ import annotations

import hashlib
import os
import json
import time
from dataclasses import dataclass, asdict, field
from pathlib import Path

import torch

from .env_batched import BatchedSnake
from .evaluate import eval_seeds, train_seeds_tensor, metrics, rollout
from .feature_spec import FEATURE_NAMES
from .features import compute_features
from .models import Layout, RunSpec, TinyPolicy
from .safety import get_guard, save_atomic, load_checkpoint


@dataclass
class ESConfig:
    pop: int = 128              # members per run (even: antithetic pairs)
    episodes: int = 4           # games per member per generation
    sigma: float = 0.1
    lr: float = 0.03
    weight_decay: float = 0.005
    max_gens: int = 300
    max_busy_minutes: float = 1e9
    max_steps_factor: float = 6.0   # training cap = factor * N^3 steps per game
    val_every: int = 10
    val_games: int = 256
    eval_games: int = 1000
    early_stop_score: float = 1.97  # stop when every run's validation fill+win >= this
    job_seed: int = 0

    # Budget fields only decide when to stop, not the training path, so changing them must not
    # invalidate a checkpoint (it did once: a budget edit restarted a job from generation 0).
    BUDGET_FIELDS = ("max_gens", "max_busy_minutes", "early_stop_score", "eval_games")

    def hash(self):
        d = {k: v for k, v in asdict(self).items() if k not in self.BUDGET_FIELDS}
        return hashlib.md5(json.dumps(d, sort_keys=True).encode()).hexdigest()[:10]

    def legacy_hash(self):
        """Hash used by checkpoints written before the budget fields were excluded."""
        return hashlib.md5(json.dumps(asdict(self), sort_keys=True).encode()).hexdigest()[:10]


class ESJob:
    def __init__(self, n, runs, cfg: ESConfig, device="cuda", ckpt_path=None, init_thetas=None, log=print):
        self.n, self.runs, self.cfg, self.device = n, runs, cfg, torch.device(device)
        self.log = log
        union = set(f for r in runs for f in r.features)
        self.features = [f for f in FEATURE_NAMES if f in union]
        self.layout = Layout(self.features, max(r.hidden for r in runs))
        R, dev = len(runs), self.device
        ms = [self.layout.masks(r, dev) for r in runs]
        self.pm = torch.stack([m[0] for m in ms]).float()
        self.im = torch.stack([m[1] for m in ms]).float()
        self.hm = torch.stack([m[2] for m in ms]).float()
        self.lin = torch.tensor([m[3] for m in ms], device=dev)
        self.penalty = torch.tensor([r.gate_penalty if r.gated else 0.0 for r in runs], device=dev)
        thetas = []
        for i, r in enumerate(runs):
            g = torch.Generator(device=dev).manual_seed(1000 + r.seed * 7919 + cfg.job_seed)
            th = self.layout.init_theta(r, g, dev)
            if init_thetas is not None and init_thetas[i] is not None:
                th = self._warm(r, init_thetas[i], th)
            thetas.append(th)
        self.theta = torch.stack(thetas)
        self.fixed = (1 - self.pm) * self.theta  # constant entries (e.g. gate=1 for non-gated)
        self.m = torch.zeros_like(self.theta)
        self.v = torch.zeros_like(self.theta)
        self.gen = 0
        self.busy = 0.0
        self.best_score = torch.full((R,), -1e9, device=dev)
        self.best_theta = self.theta.clone()
        self.history = []
        self.noise_gen = torch.Generator(device=dev).manual_seed(cfg.job_seed * 1000003 + 12345)
        self.ckpt_path = Path(ckpt_path) if ckpt_path else None
        self.done = False

    # -- warm start: copy matching weights from a TinyPolicy ---------------------
    def _warm(self, spec, pol: TinyPolicy, th):
        L = self.layout
        th = th.clone()
        if pol.arch != spec.arch:
            return th
        for j, f in enumerate(pol.features):
            if f not in spec.features:
                continue
            i = L.features.index(f)
            if spec.hidden == 0:
                a, b, (I, _) = L.slices["Wl"]
                th[a + i * 3:a + i * 3 + 3] = pol.layers[0]["W"][j].to(th)
            else:
                a, b, (I, H) = L.slices["W1"]
                th[a + i * H:a + i * H + spec.hidden] = pol.layers[0]["W"][j].to(th)
        if spec.hidden == 0:
            a, b, _ = L.slices["bl"]; th[a:b] = pol.layers[0]["b"].to(th)
        else:
            H = L.H
            a, b, _ = L.slices["b1"]; th[a:a + spec.hidden] = pol.layers[0]["b"].to(th)
            a, b, _ = L.slices["W2"]
            th[a:a + spec.hidden * 3] = pol.layers[1]["W"].reshape(-1).to(th)
            a, b, _ = L.slices["b2"]; th[a:b] = pol.layers[1]["b"].to(th)
        return th

    # -- checkpointing ------------------------------------------------------------
    def state(self):
        return {"theta": self.theta, "m": self.m, "v": self.v, "gen": self.gen, "busy": self.busy,
                "best_score": self.best_score, "best_theta": self.best_theta, "history": self.history,
                "noise_gen": self.noise_gen.get_state(), "cfg_hash": self.cfg.hash(), "done": self.done,
                "runs": [r.name for r in self.runs]}

    def save(self):
        if self.ckpt_path:
            save_atomic(self.state(), self.ckpt_path, keep_last=3)

    def try_resume(self):
        if not self.ckpt_path:
            return False
        s = load_checkpoint(self.ckpt_path)
        if not s or s.get("runs") != [r.name for r in self.runs]:
            return False
        if s.get("cfg_hash") not in (self.cfg.hash(), self.cfg.legacy_hash()):
            self.log("  checkpoint found but its training settings differ; starting fresh")
            return False
        dev = self.device
        self.theta, self.m, self.v = s["theta"].to(dev), s["m"].to(dev), s["v"].to(dev)
        self.gen, self.busy, self.history, self.done = s["gen"], s["busy"], s["history"], s["done"]
        self.best_score, self.best_theta = s["best_score"].to(dev), s["best_theta"].to(dev)
        self.noise_gen.set_state(s["noise_gen"])
        self.log(f"  resumed from checkpoint at generation {self.gen}")
        return True

    # -- core ---------------------------------------------------------------------
    def _play(self, thetas, seeds, games_per_policy, max_steps):
        """thetas [M, D]; seeds [M * games_per_policy]. Returns per-game (fill, won)."""
        M = thetas.shape[0]
        K = games_per_policy
        reps = M // len(self.runs)
        im = self.im.repeat_interleave(reps, 0)
        hm = self.hm.repeat_interleave(reps, 0)
        lin = self.lin.repeat_interleave(reps, 0)
        env = BatchedSnake(self.n, seeds, device=self.device)

        def act(env):
            x = compute_features(env, self.features).view(M, K, -1)
            return self.layout.forward(thetas, x, im, hm, lin).argmax(-1).reshape(-1)

        with torch.no_grad():
            rollout(env, act, max_steps=max_steps)
        return env

    def generation(self):
        cfg, R, P, K, D = self.cfg, len(self.runs), self.cfg.pop, self.cfg.episodes, self.layout.D
        eps = torch.randn(R, P // 2, D, device=self.device, generator=self.noise_gen) * self.pm[:, None]
        noise = torch.cat([eps, -eps], 1)
        pop = (self.theta[:, None] + cfg.sigma * noise).reshape(R * P, D)
        seeds = torch.stack([train_seeds_tensor(1 + r.seed * 7919 + cfg.job_seed, self.gen * K, K, self.device)
                             for r in self.runs])
        seeds = seeds[:, None, :].expand(R, P, K).reshape(-1)
        env = self._play(pop, seeds, K, int(cfg.max_steps_factor * self.n ** 3))
        fit = (env.length.float() / self.n ** 2 + env.won.float()).view(R, P, K).mean(2)
        gate = self.layout.view(pop, "gate").clamp(0, 1).view(R, P, -1)
        n_in = self.im.sum(1).clamp(min=1)
        fit_pen = fit - self.penalty[:, None] * (gate * self.im[:, None]).sum(2) / n_in[:, None]
        ranks = fit_pen.argsort(1).argsort(1).float()
        shaped = ranks / (P - 1) - 0.5
        grad = torch.einsum("rp,rpd->rd", shaped, noise) / (P * cfg.sigma)
        # Adam ascent
        self.m = 0.9 * self.m + 0.1 * grad
        self.v = 0.999 * self.v + 0.001 * grad * grad
        t = self.gen + 1
        mh = self.m / (1 - 0.9 ** t)
        vh = self.v / (1 - 0.999 ** t)
        step = cfg.lr * mh / (vh.sqrt() + 1e-8) - cfg.lr * cfg.weight_decay * self.theta
        self.theta = (self.theta + step * self.pm) * self.pm + self.fixed
        self.gen += 1
        return fit

    def validate(self):
        cfg, R = self.cfg, len(self.runs)
        E = cfg.val_games
        seeds = train_seeds_tensor(0xBA1, 0, E, self.device).repeat(R)
        env = self._play(self.theta, seeds, E, None)
        fill = (env.length.float() / self.n ** 2).view(R, E).mean(1)
        win = env.won.float().view(R, E).mean(1)
        score = fill + win
        better = score > self.best_score
        self.best_score = torch.where(better, score, self.best_score)
        self.best_theta = torch.where(better[:, None], self.theta, self.best_theta)
        return fill, win

    def train(self, guard=None):
        guard = guard or get_guard()
        cfg = self.cfg
        self.try_resume()
        if self.done:
            return
        t_log = time.time()
        deadline = float(os.environ.get("SNAKE_DEADLINE", "inf"))
        while self.gen < cfg.max_gens and self.busy < cfg.max_busy_minutes * 60 and time.time() < deadline:
            guard.tick(self.save)
            t0 = time.time()
            fit = self.generation()
            if self.gen % cfg.val_every == 0 or self.gen == cfg.max_gens:
                fill, win = self.validate()
                rec = {"gen": self.gen, "busy_s": round(self.busy, 1),
                       "fit_mean": fit.mean(1).tolist(), "val_fill": fill.tolist(), "val_win": win.tolist()}
                self.history.append(rec)
                if time.time() - t_log > 30 or self.gen == cfg.val_every:
                    t_log = time.time()
                    best = self.best_score.max().item()
                    self.log(f"  gen {self.gen:4d}  busy {self.busy / 60:5.1f}m  val fill mean {fill.mean():.3f} "
                             f"max {fill.max():.3f}  win max {win.max():.3f}  best score {best:.3f}  {guard.status()}")
                if bool((self.best_score >= cfg.early_stop_score).all()):
                    self.log(f"  early stop: every run reached validation score {cfg.early_stop_score}")
                    break
            # count compute only: the thermal pacer's naps inside the generation are not work
            self.busy += max(0.0, time.time() - t0 - guard.paced_s)
            guard.after_iteration()
        if self.gen % cfg.val_every != 0:
            self.validate()
        self.done = True
        self.save()

    def final_policies(self):
        return [TinyPolicy.from_flat(self.layout, self.best_theta[i], r) for i, r in enumerate(self.runs)]

    @torch.no_grad()
    def final_eval(self, count=None):
        """Evaluate every run's best weights on the fixed evaluation seeds."""
        count = count or self.cfg.eval_games
        R = len(self.runs)
        seeds = eval_seeds(self.n, count) * R
        env = self._play(self.best_theta, seeds, count, None)
        out = []
        for i in range(R):
            sl = slice(i * count, (i + 1) * count)
            sub = _SubEnv(env, sl)
            out.append(metrics(sub))
        return out


class _SubEnv:
    """A slice of a BatchedSnake, enough for ``metrics``."""

    def __init__(self, env, sl):
        self.n = env.n
        for k in ["length", "won", "steps", "death"]:
            setattr(self, k, getattr(env, k)[sl])
        self.B = self.length.shape[0]
