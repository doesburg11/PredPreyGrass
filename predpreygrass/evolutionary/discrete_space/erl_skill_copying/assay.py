"""One cohort of test predators in a saved world.

The resident predators are taken out and test predators put in their places, all born at that moment. They hunt with
the module's "erl" predator code, unchanged. A predator that has enough energy for a birth pays for it and the birth is
counted, but no young is placed, so the cohort stays the cohort."""
from collections import deque

import numpy as np

from predpreygrass.evolutionary.discrete_space.eco_evolutionary_erl_coevolution.checkpoint import load_checkpoint
from predpreygrass.evolutionary.discrete_space.eco_evolutionary_erl_coevolution.genome import Genome
from predpreygrass.evolutionary.discrete_space.eco_evolutionary_erl_coevolution.networks import evaluate
from predpreygrass.evolutionary.discrete_space.eco_evolutionary_erl_coevolution.world import (
    CARN_OBS_LAYOUTS, N_ACTIONS, Carnivore)

OBS = CARN_OBS_LAYOUTS["basic"]["dim"]
BIRTH_STD = 0.5  # as the prey founders of the same world
EVAL_ENERGY = 5.0  # the module's innate goal: more energy is good


def newborn_net(rng, skilled=False):
    """(weights, bias) at birth: no skill, only small random weights; `skilled` adds the module's built-in hunting rule."""
    w = rng.normal(0.0, BIRTH_STD, size=(OBS, N_ACTIONS))
    if skilled:
        i = np.arange(N_ACTIONS)
        w[i, i] += 10.0
        w[4 + i, i] -= 10.0
    return w, rng.normal(0.0, BIRTH_STD, size=N_ACTIONS)


def skill(net):
    """(chase, avoid): how strongly prey in a direction, or an obstacle there, favours that direction over the others."""
    w = net[0] - net[0].mean(axis=1, keepdims=True)
    i = np.arange(N_ACTIONS)
    return float(w[i, i].mean()), float(w[4 + i, i].mean())


def load(path, cfg=None):
    w = load_checkpoint(path)
    w.cfg = {**w.cfg, "carnivore_mode": "erl", "carnivore_reward_baseline": None, "carnivore_trace_decay": None, **(cfg or {})}
    w.carnivore_mode = "erl"
    return w


def places(path):
    return len(load_checkpoint(path).carnivores)


def swap_rewards(w, rng, size=1000):
    """Control: every predator learns from the reward of a random recent step of ANOTHER predator, so the rewards are of
    the same kind but say nothing about its own move. No other reward known yet: it learns nothing that step. Uses its
    own random numbers."""
    act, pool = w._erl_carnivore_action, deque(maxlen=size)

    def action(c):
        if c.prev_obs is not None:
            now = evaluate(w._observe_carnivore(c), c.genome.eval_weights, c.genome.eval_bias)
            own, reward = now - c.prev_eval, 0.0
            if any(who != c.carnivore_id for who, _ in pool):
                while True:
                    who, reward = pool[rng.integers(len(pool))]
                    if who != c.carnivore_id:
                        break
            pool.append((c.carnivore_id, own))
            c.prev_eval = now - reward
        return act(c)

    w._erl_carnivore_action = action


def run_cohort(path, nets, steps, seed, learn, cfg=None, marks=(), swapped=False):
    """Put predator j, born with nets[j], on the place of resident j. Returns per predator: food eaten (energy), kills,
    births paid, age at death (steps + 1 if alive at the end), and its network at each age in `marks` (None if dead)."""
    w = load(path, cfg)
    if not learn:
        w.cfg["carnivore_lr_positive"] = w.cfg["carnivore_lr_negative"] = 0.0
    w.rng = np.random.default_rng(seed)
    if swapped:
        swap_rewards(w, np.random.default_rng([seed, 1]))
    spots = [(c.row, c.col) for c in sorted(w.carnivores, key=lambda c: c.carnivore_id)]
    assert len(nets) <= len(spots)
    for s in spots:
        del w.occupant[s]
    goal = np.zeros(OBS)
    goal[-2] = EVAL_ENERGY
    cohort = []
    for j, (weights, bias) in enumerate(nets):
        row, col = spots[j]
        c = Carnivore(carnivore_id=10_000_000 + j, row=row, col=col, energy=w.cfg["initial_energy_carnivore"],
                      health=w.cfg["initial_health_carnivore"], genome=Genome(goal, 0.0, weights.copy(), bias.copy()),
                      born_step=w.current_step)
        w._init_live_network(c)
        cohort.append(c)
        w.occupant[(row, col)] = c
    w.carnivores = list(cohort)
    n = len(cohort)
    food, births, died = np.zeros(n), np.zeros(n, int), np.full(n, steps + 1)
    index = {id(c): j for j, c in enumerate(cohort)}
    act, t0 = w._resolve_carnivore_action, w.current_step

    def resolve(c, action):
        before = c.energy
        act(c, action)
        food[index[id(c)]] += max(0.0, c.energy - before)

    def pay_births():
        for c in w.carnivores:
            if c.alive and c.energy >= w.cfg["carnivore_reproduction_energy_threshold"]:
                c.energy -= w.cfg["carnivore_reproduction_energy_cost"]
                births[index[id(c)]] += 1

    def dead(c, step):
        died[index[id(c)]] = step - t0

    w._resolve_carnivore_action, w._handle_carnivore_reproduction, w.on_carnivore_death = resolve, pay_births, dead
    nets_at = {}
    for s in range(1, steps + 1):
        w.step()
        if s in marks:
            nets_at[s] = [(c.live_weights.copy(), c.live_bias.copy()) if c.alive else None for c in cohort]
    return {"food": food, "kills": np.array([c.kills for c in cohort]), "births": births, "died": died, "nets": nets_at,
            "prey": len(w.agents)}
