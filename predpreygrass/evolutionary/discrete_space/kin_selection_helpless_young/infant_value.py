"""Helpless-infant screen (PREREG_HI.md): what is energy worth to a dependent infant of a neighbour, against what it costs a fertile adult?
No help gene. Same design as kin_selection_small_world/newborn_value.py, in the world with helpless infants (helpless_world.py).

World: M0's world with one change of life history: infants depend on their mother for DEPEND steps (helpless_world). At each fork three copies run on:
  * original;
  * gift copy: k random eligible infants get GIFT extra energy;
  * cost copy: k random eligible adults lose GIFT energy.
Eligible infant: dependent (born after step 0, at most DEPEND steps old), with an eligible adult other than its mother within VIEW cells.
Eligible adult: not dependent, at least ADULT steps old, more than GIFT energy, with a dependent infant other than its own child within VIEW cells
(a possible helper by place). k = min(4, max(1, eligible infants // 2)), the same in both
copies, so gifts stay rare (a few per fork among about 75 predators).
Outcome of a predator alive at the fork: its descendants born after the fork (ageing.credit), at MARKS steps. Gain b of a treated infant = gift copy
minus original; loss c of a treated adult = original minus cost copy. These are effects of moving energy, in descendants, not regressions on a gene.
"""
import time

import numpy as np

from ..eco_evolutionary_kin_selection import fast_world as f
from ..eco_evolutionary_kin_selection.ageing import credit, shift
from . import helpless_world as h

SCALE, SIGMA, BURN = 4, 0.03, 1500  # scale 4 (100 x 100), DEPEND 60: chosen by pilot (PREREG_HI.md)
GIFT, ADULT, VIEW, DEPTH = 2.5, 50, 3, 500
FORKS, WINDOW, MARKS, K_MAX = 10, 750, (200, 750), 4


def eligible(t0, born, x, y, energy, nums, mother, depend, hungry=None):
    """Indices (among living predators) of eligible infants and eligible adults (an adult never counts for its own child).
    hungry: if given, only infants with energy below it are eligible (PREREG_HUNGRY.md)."""
    age = t0 - born
    young = (born > 0) & (age < depend)  # dependent during the next step
    if hungry is not None:
        young &= energy < hungry
    young = np.flatnonzero(young)
    old = np.flatnonzero((age >= max(ADULT, depend)) & (energy > GIFT))
    if not len(young) or not len(old):
        return young[:0], old[:0]
    d = np.maximum(np.abs(x[young][:, None] - x[old][None, :]), np.abs(y[young][:, None] - y[old][None, :])) <= VIEW
    d &= mother[young][:, None] != nums[old][None, :]
    return young[d.any(1)], old[d.any(0)]


def kin_near(sim, donors, infants, nums, born, x, y, t0, mother):
    """For each pair (adult, infant within VIEW): infant descends from the adult; both descend from one ancestor alive DEPTH steps ago."""
    pairs = own = same = 0
    for i in donors:
        for j in infants:
            if max(abs(x[i] - x[j]), abs(y[i] - y[j])) <= VIEW and mother[j] != nums[i]:  # mother-child pairs are not allocare pairs
                pairs += 1
                own += sim.ancestor(int(nums[j]), int(born[i])) == nums[i]
                same += sim.ancestor(int(nums[i]), t0 - DEPTH) == sim.ancestor(int(nums[j]), t0 - DEPTH)
    return pairs, int(own), int(same)


def one_fork(sim, rng, window=WINDOW, marks=MARKS, hungry=None):
    """"none" if no eligible pair now (the caller steps on and tries again); {"extinct": [copies]} if a copy died out during the window."""
    w = sim.w
    t0 = w.t
    nums, born, x, y, mother = w.get("num"), w.get("born"), w.get("x"), w.get("y"), w.get("mother")
    energy = w.e[: w.n][w.a[0, : w.n] == f.PRED].copy()
    young, old = eligible(t0, born, x, y, energy, nums, mother, w.depend, hungry)
    if not len(young):
        return "none"
    k = min(K_MAX, max(1, len(young) // 2), len(old))  # at most K_MAX gifts per fork, so help stays rare in the larger world
    given, taken = rng.permutation(young)[:k], rng.permutation(old)[:k]
    pairs = kin_near(sim, old, young, nums, born, x, y, t0, mother)
    gift, cost = sim.fork(), sim.fork()
    shift(gift, given, GIFT)
    shift(cost, taken, -GIFT)
    alive_mother = np.isin(mother[given], nums)
    out = {"step": t0, "predators": int(w.counts()[0]), "prey": int(w.counts()[1]), "eligible infants": len(young), "eligible adults": len(old),
           "treated infants with a living mother": int(alive_mother.sum()), "infant age": [int(t0 - born[i]) for i in given],
           "k": int(k), "infant energy": [float(v) for v in energy[given]], "adult energy": [float(v) for v in energy[taken]],
           "pairs (not mother-child), own descendant, same ancestor": pairs, "marks": {}}
    for t in range(1, window + 1):
        for s in (sim, gift, cost):
            s.step()
        dead = [name for name, s in (("original", sim), ("gift", gift), ("cost", cost)) if 0 in s.w.counts()]
        if dead:
            return {"extinct": dead, "step": t0, "after": t}
        if t in marks:
            base, plus, minus = credit(sim, nums, t0), credit(gift, nums, t0), credit(cost, nums, t0)
            rest_g, rest_c = np.setdiff1d(np.arange(len(nums)), given), np.setdiff1d(np.arange(len(nums)), taken)
            out["marks"][str(t)] = {"gain": [float(v) for v in (plus - base)[given]], "loss": [float(v) for v in (base - minus)[taken]],
                                    "others, gift copy": float((plus - base)[rest_g].sum()), "others, cost copy": float((minus - base)[rest_c].sum()),
                                    "predators": [int(s.w.counts()[0]) for s in (sim, gift, cost)]}
    return out


def run(runs_dir, policy, seed, forks=FORKS, burn=BURN, window=WINDOW, marks=MARKS, device="cpu", depend=h.DEPEND, reserve=h.RESERVE, hungry=None):
    t0 = time.time()
    sim = h.Sim(runs_dir, policy, seed, SCALE, SIGMA, device, depend=depend, reserve=reserve)
    for _ in range(burn):
        sim.step()
        if 0 in sim.w.counts():
            return {"policy": policy, "seed": seed, "end": "extinct", "forks": [], "seconds": time.time() - t0, **infants(sim)}
    rng = np.random.default_rng([seed, 41])
    out, waits = [], 0
    while len(out) < forks:
        r = one_fork(sim, rng, window, marks, hungry)
        if isinstance(r, dict) and "extinct" in r:  # forks finished before stay counted; this one and later ones are lost
            return {"policy": policy, "seed": seed, "end": "extinct", "forks": out, "lost fork": r, "seconds": time.time() - t0, **infants(sim)}
        if r == "none":
            sim.step()
            waits += 1
            if 0 in sim.w.counts():
                return {"policy": policy, "seed": seed, "end": "extinct", "forks": out, "seconds": time.time() - t0, **infants(sim)}
            continue
        out.append(r)
    return {"policy": policy, "seed": seed, "end": "done", "forks": out, "waits": waits, "seconds": time.time() - t0, **infants(sim)}


def infants(sim):
    return {"infants died, weaned (original copy, whole run)": [sim.w.infant_deaths, sim.w.weaned]}
