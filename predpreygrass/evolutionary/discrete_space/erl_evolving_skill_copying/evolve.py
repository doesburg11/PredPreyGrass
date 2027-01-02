"""Predators with real young in a saved world of erl_skill_copying, with an inherited willingness to copy.

Every predator carries genes: the network it would be born with, and willing (1) or not (0). A young has one parent.
It inherits the parent's genes with small mutations. An unwilling young is born with the behaviour in its genes; a
willing one with a copy of what its parent does NOW, learning included, with copying errors of the same size as the
mutations. So what the parent learned is handed on only by the willing. Everything else is the world's own
rule (energy needed for a birth, its cost, the place of the young, learning, hunting, death)."""
import numpy as np

from predpreygrass.evolutionary.discrete_space.eco_evolutionary_erl_coevolution.genome import Genome
from predpreygrass.evolutionary.discrete_space.eco_evolutionary_erl_coevolution.world import N_ACTIONS, Carnivore
from predpreygrass.evolutionary.discrete_space.erl_skill_copying.assay import (
    BIRTH_STD, EVAL_ENERGY, OBS, load, skill, swap_rewards)

ARMS = ("learned", "swapped", "neutral")  # neutral: the willingness gene is carried but does nothing


def founder_net(rng, inborn):
    """Small random weights plus `inborn` times the module's built-in hunting rule (0 = no skill, 1 = the full rule)."""
    w = rng.normal(0.0, BIRTH_STD, size=(OBS, N_ACTIONS))
    i = np.arange(N_ACTIONS)
    w[i, i] += 10.0 * inborn
    w[4 + i, i] -= 10.0 * inborn
    return w, rng.normal(0.0, BIRTH_STD, size=N_ACTIONS)


def with_errors(w, b, rng, rate, std):
    """A copy in which each number changes with probability `rate`; used for genes and for copied behaviour alike."""
    return tuple(x + (rng.random(x.shape) < rate) * rng.normal(0.0, std, size=x.shape) for x in (w, b))


def young_networks(parent, arm, gen, rate, std):
    """(genes, behaviour at birth) of a young. Copying errors are drawn in every arm, so the arms use alike numbers."""
    genes = with_errors(parent.genome.action_weights, parent.genome.action_bias, gen, rate, std)
    copied = with_errors(parent.live_weights, parent.live_bias, gen, rate, std)
    return genes, copied if parent.ctype and arm != "neutral" else tuple(x.copy() for x in genes)


def run(path, nets, willing, arm, steps, seed, speed, every=500, cfg=None):
    """Founder j (genes nets[j], willing[j]) takes the place of resident j. Returns the state at the start, every `every`
    steps and at the end. Stops early if the predators or the prey are gone."""
    assert arm in ARMS
    w = load(path, cfg)
    assert not w.cfg.get("carnivore_energy_conserving_birth")  # young start with the world's fixed initial energy
    w.cfg["carnivore_lr_positive"], w.cfg["carnivore_lr_negative"] = speed
    w.rng = np.random.default_rng(seed)
    gen = np.random.default_rng([seed, 2])  # for genes and copying, so that the arms draw alike
    if arm == "swapped":
        swap_rewards(w, np.random.default_rng([seed, 1]))
    rate, std = w.cfg["carnivore_mutation_rate"], w.cfg["carnivore_mutation_std"]
    goal = np.zeros(OBS)
    goal[-2] = EVAL_ENERGY

    def place(weights, bias, kind, row, col, generation):
        c = Carnivore(carnivore_id=w._next_carnivore_id, row=row, col=col, energy=w.cfg["initial_energy_carnivore"],
                      health=w.cfg["initial_health_carnivore"], genome=Genome(goal, 0.0, weights, bias),
                      born_step=w.current_step, generation=generation, ctype=int(kind))
        w._next_carnivore_id += 1
        w._init_live_network(c)
        w.occupant[(row, col)] = c
        return c

    spots = [(c.row, c.col) for c in sorted(w.carnivores, key=lambda c: c.carnivore_id)]
    assert len(nets) == len(willing) <= len(spots)
    for s in spots:
        del w.occupant[s]
    w.carnivores = [place(a.copy(), b.copy(), k, *s, 0) for (a, b), k, s in zip(nets, willing, spots)]

    def births():
        young = []
        for p in w.carnivores:
            if not p.alive or p.energy < w.cfg["carnivore_reproduction_energy_threshold"]:
                continue
            if len(w.carnivores) + len(young) >= w.cfg["max_population_cap"]:
                continue
            cell = w._nearest_empty_adjacent(p.row, p.col)
            if cell is None:
                continue
            p.energy -= w.cfg["carnivore_reproduction_energy_cost"]
            p.offspring_count += 1
            genes, behaviour = young_networks(p, arm, gen, rate, std)
            c = place(*genes, p.ctype, *cell, p.generation + 1)
            c.live_weights, c.live_bias = behaviour
            w.carnivore_births += 1
            young.append(c)
        w.carnivores.extend(young)

    w._handle_carnivore_reproduction = births
    rows = []
    for s in range(steps + 1):
        if s:
            w.step()
        n = len(w.carnivores)
        if s % every == 0 or n == 0 or not w.agents:
            k = np.array([c.ctype for c in w.carnivores])
            rows.append({"step": s, "predators": n, "willing": int(k.sum()), "prey": len(w.agents),
                         "generation": float(np.mean([c.generation for c in w.carnivores])) if n else None,
                         "chase_genes": [_mean_chase(w.carnivores, t, False) for t in (0, 1)],
                         "chase_now": [_mean_chase(w.carnivores, t, True) for t in (0, 1)]})
            if n == 0 or not w.agents:
                break
    return rows


def _mean_chase(carnivores, kind, now):
    x = [skill((c.live_weights if now else c.genome.action_weights, None))[0] for c in carnivores if c.ctype == kind]
    return float(np.mean(x)) if x else None
