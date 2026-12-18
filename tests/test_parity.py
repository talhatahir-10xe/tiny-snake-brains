"""The batched PyTorch arena must play exactly the same games as the reference."""
import random

import pytest
import torch

from snakelab.env_reference import SnakeGame
from snakelab.env_batched import BatchedSnake
from snakelab.features import compute_features
from snakelab.features_reference import features as ref_features
from snakelab.rng import hash32, hash32_torch, TEST_VECTORS, episode_seed


def test_hash_vectors():
    for s, c, h in TEST_VECTORS:
        assert hash32(s, c) == h
        t = hash32_torch(torch.tensor([s]), torch.tensor([c]))
        assert int(t[0]) == h


def _biased_actions(rng, games, B):
    # Mostly straight, sometimes turn: longer, more interesting games than uniform.
    return [rng.choices([0, 1, 2], weights=[1, 3, 1])[0] for _ in range(B)]


def _greedy_safe(g, rng):
    """Avoid deadly moves when possible so games reach long lengths."""
    safe = [a for a in range(3) if not g.is_deadly(a)]
    return rng.choice(safe) if safe and rng.random() < 0.95 else rng.randrange(3)


DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


@pytest.mark.parametrize("device", DEVICES)  # cuda also exercises the torch.compile path
@pytest.mark.parametrize("n", [4, 6, 8])
@pytest.mark.parametrize("policy", ["random", "safe"])
def test_env_and_feature_parity(n, policy, device):
    B = 24
    rng = random.Random(n * 7 + (policy == "safe"))
    seeds = [episode_seed(123 + n, i) for i in range(B)]
    games = [SnakeGame(n, s) for s in seeds]
    env = BatchedSnake(n, seeds, device=device)
    steps = 400 if n > 4 else 200
    for t in range(steps):
        # Compare state.
        for b, g in enumerate(games):
            assert bool(env.done[b]) == g.done, (t, b)
            if g.done:
                continue
            assert (int(env.head_r[b]), int(env.head_c[b])) == g.head, (t, b)
            assert int(env.heading[b]) == g.heading
            assert int(env.length[b]) == g.length
            assert int(env.food[b]) == g.food, (t, b)
            assert env.grid[b].tolist() == g.body_age_grid(), (t, b)
            assert int(env.steps_since_food[b]) == g.steps_since_food
        # Compare features on live games.
        live = [b for b, g in enumerate(games) if not g.done]
        if not live:
            break
        feats = compute_features(env).cpu()
        for b in live[:8]:
            ref = torch.tensor(ref_features(games[b]), dtype=torch.float64)
            assert torch.allclose(feats[b].double(), ref, atol=1e-6), (t, b, (feats[b].double() - ref).abs().argmax())
        # Step both.
        if policy == "random":
            acts = _biased_actions(rng, games, B)
        else:
            acts = [_greedy_safe(g, rng) if not g.done else 1 for g in games]
        rew, done = env.step(torch.tensor(acts, device=device))
        for b, g in enumerate(games):
            if g.done:
                assert float(rew[b]) == 0.0
                continue
            r, d = g.step(acts[b])
            assert float(rew[b]) == r, (t, b)
            assert bool(done[b]) == d
            assert int(env.death[b]) == g.death
            assert bool(env.won[b]) == g.won


def test_small_board_can_win():
    """On a 2-wide trick board the reference reaches a win via a cycle; check the
    batched env agrees on win detection using a Hamiltonian cycle on 4x4."""
    from snakelab.baselines import hamiltonian_actions_reference
    n = 4
    g = SnakeGame(n, 99)
    env = BatchedSnake(n, [99])
    while not g.done:
        a = hamiltonian_actions_reference(g)
        g.step(a)
        env.step(torch.tensor([a]))
    assert g.won and bool(env.won[0]) and int(env.length[0]) == n * n
