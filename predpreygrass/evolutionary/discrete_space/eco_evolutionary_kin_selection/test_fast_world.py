"""KS-00 for the fast world: replaying the engine's actions gives the engine's world, number for number."""
import os
from pathlib import Path

import numpy as np
import pytest

from predpreygrass.non_evolutionary.discrete_space.base_environment_discrete.config_env import config_env
from predpreygrass.non_evolutionary.discrete_space.base_environment_discrete.predpreygrass_rllib_env import PredPreyGrass

from . import fast_world as f
from .simulation import policy

RUNS = Path(os.environ.get("PPG_RUNS", "/home/doesburg/Projects/PredPreyGrass/predpreygrass/non_evolutionary/discrete_space/"
                           "base_environment_discrete/runs"))


class Recording(PredPreyGrass):
    """The engine, unchanged; only notes the birth places that were not next to the parent."""

    def _find_available_spawn_position(self, reference_position, occupied_positions):
        pos = super()._find_available_spawn_position(reference_position, occupied_positions)
        if pos is not None and abs(pos[0] - reference_position[0]) + abs(pos[1] - reference_position[1]) != 1:
            self.far.append(pos)
        return pos


def same_start(env):
    w = f.FastWorld(0, order="engine")
    xy = lambda d: np.array(list(d.values()), np.int64)  # noqa: E731
    w._place(env.grid_size, xy(env.predator_positions), xy(env.prey_positions), xy(env.grass_positions))
    return w


def compare(env, w, obs):
    names = [f"{('predator', 'prey')[s]}_{k}" for s, k in w.a[:2, : w.n].T]
    assert names == list(env.agent_positions)
    assert w.a[2:4, : w.n].T.tolist() == [list(map(int, p)) for p in env.agent_positions.values()]
    assert w.e[: w.n].tolist() == [env.agent_energies[a] for a in names]
    assert np.array_equal(w.g, env.grid_world_state[1:])
    for s in (f.PRED, f.PREY):
        o, who = w.observe(s)
        for k, i in enumerate(who):
            assert np.array_equal(o[k], obs[names[i]].astype(np.float32))
    return names


def replay(env, choose, steps, seed):
    obs, _ = env.reset(seed=seed)
    w = same_start(env)
    far = 0
    for t in range(steps):
        names = compare(env, w, obs)
        assert env.agents[: len(names)] != [] and w.counts() == (env.current_num_predators, env.current_num_prey)
        act = choose(env, obs, [a for a in env.agents if a in env.agent_positions])
        env.far = []
        obs, _, done, _, _ = env.step(act)
        far += len(env.far)
        assert w.step(np.array([act[a] for a in names]), np.array(env.far, np.int64).reshape(-1, 2)) == len(env.far)
        if done["__all__"]:
            break
    assert w.next.tolist() == [env._next_predator_idx, env._next_prey_idx]
    assert w.events[0, :, 0].sum() == env.episode_births["predator"] and w.events[1, :, 0].sum() == env.episode_births["prey"]
    assert w.events[1, :, 1:3].sum() == env.episode_deaths["prey"]
    return t + 1, far


@pytest.mark.parametrize("seed", range(4))
def test_same_as_engine_crowded(seed):
    """Many animals, so that blocked moves, shared cells and births with no free neighbour occur. Random and rule-based actions."""
    r = np.random.default_rng(seed)
    cfg = dict(config_env, grid_size=12, n_initial_active_predator=14, n_initial_active_prey=40, initial_num_grass=60, max_steps=400)
    rule = (lambda env, obs, ags: {a: policy(env, a, obs[a], r) for a in ags}) if seed % 2 else (
        lambda env, obs, ags: {a: int(r.integers(9)) for a in ags})
    steps, _ = replay(Recording(cfg), rule, 400, seed)
    assert steps > 20


@pytest.mark.skipif(not RUNS.exists(), reason="trained policies are not in git")
@pytest.mark.parametrize("seed", range(3))
def test_same_as_engine_with_trained_policies(seed):
    """The original world and size, 600 steps with both species alive."""
    from .trained_policies import load, sampled_actions

    choose, r = sampled_actions(load(RUNS, 43 + seed)), np.random.default_rng(seed)
    env = Recording(dict(config_env))
    steps, far = replay(env, lambda env, obs, ags: choose(env, obs, ags, r), 600, seed)
    assert steps == 600 and env.episode_births["predator"] > 20


@pytest.mark.skipif(not RUNS.exists(), reason="trained policies are not in git")
def test_networks_are_rllibs():
    import torch

    from .networks import load_weights, logits, logits_each
    from .trained_policies import load

    for s, size in (("predator", 7), ("prey", 9)):
        x = (np.random.default_rng(1).random((6, 4, size, size)) * 5).astype(np.float32)
        want, w = load(RUNS, 44)[s](x), load_weights(RUNS, 44, s)
        assert np.allclose(logits(w, torch.from_numpy(x)), want, atol=1e-4)
        each = [torch.stack([p * (1 + k) for k in range(6)]) for p in w]
        got = logits_each(each, torch.from_numpy(x))
        for k in range(6):
            assert np.allclose(got[k], logits([p * (1 + k) for p in w], torch.from_numpy(x[k : k + 1]))[0], rtol=1e-4, atol=1e-3)


def wander(w, steps, seed=0):
    r = np.random.default_rng(seed)
    for _ in range(steps):
        w.step(r.integers(0, 9, w.n))
    return w


def test_scale_and_founders():
    w = f.FastWorld(1, scale=4)
    assert w.g.shape == (3, 100, 100) and w.counts() == (96, 128) and w.has_grass.sum() == 1600
    assert w.get("allele").sum() == 48 and len(set(w.get("lineage"))) == 96


def test_books_balance():
    w = wander(f.FastWorld(1, scale=4), 150)
    for s in (0, 1):
        b, c, d, _, o = w.events[s].sum(0)
        assert w.counts()[s] == (96, 128)[s] + b - c - d - o
    assert w.events[1, 1].sum() == 0  # prey carry no allele
    occ = np.zeros_like(w.occ)
    np.add.at(occ, (w.a[2, : w.n], w.a[3, : w.n]), 1)
    assert np.array_equal(occ, w.occ)


def test_allele_halves_the_loss_of_predators_only():
    w = f.FastWorld(1, scale=2, loss_factor=0.5)
    e = w.e[: w.n].copy()
    w.g[1:] = 0
    w.has_grass[:] = False
    k = w.counts()[0]
    w.step(np.full(w.n, 4))
    assert w.e[:k] == pytest.approx(e[:k] - np.where(w.get("allele") == 1, 0.075, 0.15))
    assert w.e[k : w.n] == pytest.approx(e[k:] - 0.05)


@pytest.mark.parametrize("scatter", [False, True])
def test_birth_place_and_inheritance(scatter):
    far = []
    for seed in range(60):
        w = f.FastWorld(seed, scale=2, scatter=scatter)
        w.e[0] = 20.0
        w.step(np.full(w.n, 4))
        i = np.flatnonzero((w.a[0, : w.n] == 0) & (w.a[1, : w.n] == 24))[0] if w.next[0] == 25 else None
        assert i is not None and w.a[6, i] == 0 and w.a[5, i] == 0 and w.a[4, i] == w.a[4, 0] and w.e[i] == 5
        far.append(np.abs(w.a[2:4, i] - w.a[2:4, 0]).sum())
    assert (np.mean(far) > 15) if scatter else (max(far) == 1)


def test_same_seed_same_run():
    a, b = (wander(f.FastWorld(3, scale=2), 80) for _ in range(2))
    assert a.n == b.n and np.array_equal(a.e[: a.n], b.e[: b.n])
