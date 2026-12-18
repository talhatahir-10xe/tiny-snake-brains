"""PPO (clipped, with GAE) on the batched arena.

The policy is a tiny MLP exactly like the ES models; the value network is a
separate, slightly larger MLP (inputs -> 64 -> 1). Only the *policy* counts as
"the model" - the value network is a training aid and isn't needed to play.

Games auto-reset: when one ends, that slot restarts at once with the next seed
from a training seed schedule (even seeds; evaluation seeds are odd).
"""
from __future__ import annotations

import time
from dataclasses import dataclass, asdict

import torch

from .safety import pace
import torch.nn as nn

from .env_batched import BatchedSnake
from .evaluate import train_seeds_tensor
from .features import compute_features
from .models import TinyPolicy, hidden_of
from .safety import get_guard, save_atomic, load_checkpoint


@dataclass
class PPOConfig:
    envs: int = 1024
    horizon: int = 64
    epochs: int = 4
    minibatches: int = 8
    gamma: float = 0.99
    lam: float = 0.95
    clip: float = 0.2
    lr: float = 3e-3
    ent: float = 0.01
    vf: float = 0.5
    max_busy_minutes: float = 3.0
    seed: int = 0


class Policy(nn.Module):
    def __init__(self, n_in, H):
        super().__init__()
        self.H = H
        self.net = nn.Linear(n_in, 3) if H == 0 else nn.Sequential(nn.Linear(n_in, H), nn.Tanh(), nn.Linear(H, 3))

    def forward(self, x):
        return self.net(x)

    def tiny(self, name, features, meta):
        mods = [self.net] if self.H == 0 else [self.net[0], self.net[2]]
        layers = []
        for i, m in enumerate(mods):
            act = "tanh" if (self.H and i == 0) else "none"
            layers.append({"W": m.weight.detach().t().cpu().clone(), "b": m.bias.detach().cpu().clone(),
                           "activation": act})
        return TinyPolicy(name, features, layers, meta)


def train_ppo(n, features, arch, cfg: PPOConfig, device="cuda", ckpt_path=None, log=print):
    guard = get_guard()
    torch.manual_seed(cfg.seed)
    I = len(features)
    pol = Policy(I, hidden_of(arch)).to(device)
    val = nn.Sequential(nn.Linear(I, 64), nn.Tanh(), nn.Linear(64, 1)).to(device)
    opt = torch.optim.Adam(list(pol.parameters()) + list(val.parameters()), lr=cfg.lr, eps=1e-5)
    B, T = cfg.envs, cfg.horizon
    seed_base = 77 + cfg.seed * 1009
    next_seed = B
    env = BatchedSnake(n, train_seeds_tensor(seed_base, 0, B, device), device=device)
    busy, updates, hist = 0.0, 0, []
    ep_fill, ep_won = [], []

    state = load_checkpoint(ckpt_path) if ckpt_path else None
    if state:
        pol.load_state_dict(state["pol"]); val.load_state_dict(state["val"]); opt.load_state_dict(state["opt"])
        busy, updates, hist, next_seed = state["busy"], state["updates"], state["hist"], state["next_seed"]
        env = BatchedSnake(n, train_seeds_tensor(seed_base, next_seed, B, device), device=device)
        next_seed += B
        log(f"  PPO resumed at update {updates}")

    def save():
        if ckpt_path:
            save_atomic({"pol": pol.state_dict(), "val": val.state_dict(), "opt": opt.state_dict(), "busy": busy,
                         "updates": updates, "hist": hist, "next_seed": next_seed}, ckpt_path, keep_last=2)

    t_log = time.time()
    while busy < cfg.max_busy_minutes * 60:
        guard.tick(save)
        t0 = time.time()
        obs = torch.zeros(T, B, I, device=device)
        acts = torch.zeros(T, B, dtype=torch.long, device=device)
        logps = torch.zeros(T, B, device=device)
        rews = torch.zeros(T, B, device=device)
        dones = torch.zeros(T, B, device=device)
        vals = torch.zeros(T + 1, B, device=device)
        with torch.no_grad():
            for t in range(T):
                x = compute_features(env, features)
                logits = pol(x)
                dist = torch.distributions.Categorical(logits=logits)
                a = dist.sample()
                obs[t], acts[t], logps[t] = x, a, dist.log_prob(a)
                vals[t] = val(x)[:, 0]
                r, d = env.step(a)
                if t % 16 == 15:
                    pace()
                rews[t], dones[t] = r, d.float()
                if bool(d.any()):
                    ep_fill.append((env.length[d].float() / n ** 2).mean().item())
                    ep_won.append(env.won[d].float().mean().item())
                    k = int(d.sum())
                    env.reset_where(d, train_seeds_tensor(seed_base, next_seed, k, device))
                    next_seed += k
            vals[T] = val(compute_features(env, features))[:, 0]
            adv = torch.zeros(T, B, device=device)
            last = torch.zeros(B, device=device)
            for t in reversed(range(T)):
                nonterm = 1.0 - dones[t]
                delta = rews[t] + cfg.gamma * vals[t + 1] * nonterm - vals[t]
                last = delta + cfg.gamma * cfg.lam * nonterm * last
                adv[t] = last
            ret = adv + vals[:T]
        bo, ba, bl = obs.reshape(T * B, I), acts.reshape(-1), logps.reshape(-1)
        badv, bret = adv.reshape(-1), ret.reshape(-1)
        badv = (badv - badv.mean()) / (badv.std() + 1e-8)
        mb = T * B // cfg.minibatches
        for _ in range(cfg.epochs):
            perm = torch.randperm(T * B, device=device)
            for i in range(cfg.minibatches):
                idx = perm[i * mb:(i + 1) * mb]
                dist = torch.distributions.Categorical(logits=pol(bo[idx]))
                lp = dist.log_prob(ba[idx])
                ratio = (lp - bl[idx]).exp()
                pg = -torch.min(ratio * badv[idx], ratio.clamp(1 - cfg.clip, 1 + cfg.clip) * badv[idx]).mean()
                vl = (val(bo[idx])[:, 0] - bret[idx]).pow(2).mean()
                loss = pg + cfg.vf * vl - cfg.ent * dist.entropy().mean()
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(list(pol.parameters()) + list(val.parameters()), 0.5)
                opt.step()
        updates += 1
        busy += time.time() - t0
        guard.after_iteration()
        if ep_fill:
            hist.append({"update": updates, "busy_s": busy, "fill": sum(ep_fill[-50:]) / len(ep_fill[-50:]),
                         "win": sum(ep_won[-50:]) / len(ep_won[-50:])})
        if time.time() - t_log > 30:
            t_log = time.time()
            h = hist[-1] if hist else {}
            log(f"  PPO update {updates} busy {busy / 60:.1f}m train fill {h.get('fill', 0):.3f} "
                f"win {h.get('win', 0):.3f} {guard.status()}")
    save()
    return pol, hist, busy
