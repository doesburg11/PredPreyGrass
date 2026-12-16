"""Screen before M1 (PREREG_NV.md): what is energy worth to a newborn neighbour, against what it costs a fertile adult? No help gene.

World: M0's (keyed discrete world at scale 2, 50 x 50, original rules without ageing, newborns next to their mother, predators inheriting their
network, prey frozen). At each fork three copies run on:
  * original;
  * gift copy: k random eligible newborns get GIFT extra energy;
  * cost copy: k random eligible adults lose GIFT energy.
Eligible newborn: at most NEWBORN steps old, with an eligible adult within VIEW cells. Eligible adult: at least ADULT steps old, more than GIFT
energy, with a newborn of at most NEWBORN steps within VIEW cells (a possible helper by place). k = max(1, eligible newborns // 2), the same in both
copies, so gifts stay rare (a few per fork among about 75 predators).
Outcome of a predator alive at the fork: its descendants born after the fork (ageing.credit), at MARKS steps. Gain b of a treated newborn = gift copy
minus original; loss c of a treated adult = original minus cost copy. These are effects of moving energy, in descendants, not regressions on a gene.
"""
import time

import numpy as np

from ..eco_evolutionary_kin_selection import competition as c
from ..eco_evolutionary_kin_selection import fast_world as f
from ..eco_evolutionary_kin_selection.ageing import credit, shift

SCALE, SIGMA, BURN = 2, 0.03, 1500
GIFT, NEWBORN, ADULT, VIEW, DEPTH = 2.5, 10, 50, 3, 500
FORKS, WINDOW, MARKS = 10, 750, (200, 750)


def eligible(t0, born, x, y, energy):
    """Indices (among living predators) of eligible newborns and eligible adults."""
    age = t0 - born
    young = np.flatnonzero(age <= NEWBORN)
    old = np.flatnonzero((age >= ADULT) & (energy > GIFT))
    if not len(young) or not len(old):
        return young[:0], old[:0]
    d = np.maximum(np.abs(x[young][:, None] - x[old][None, :]), np.abs(y[young][:, None] - y[old][None, :])) <= VIEW
    return young[d.any(1)], old[d.any(0)]


def kin_near(sim, donors, newborns, nums, born, x, y, t0):
    """For each pair (adult, newborn within VIEW): newborn descends from the adult; both descend from one ancestor alive DEPTH steps ago."""
    pairs = own = same = 0
    for i in donors:
        for j in newborns:
            if max(abs(x[i] - x[j]), abs(y[i] - y[j])) <= VIEW:
                pairs += 1
                own += sim.ancestor(int(nums[j]), int(born[i])) == nums[i]
                same += sim.ancestor(int(nums[i]), t0 - DEPTH) == sim.ancestor(int(nums[j]), t0 - DEPTH)
    return pairs, int(own), int(same)


def one_fork(sim, rng, window=WINDOW, marks=MARKS):
    """"none" if no eligible pair now (the caller steps on and tries again); {"extinct": [copies]} if a copy died out during the window."""
    w = sim.w
    t0 = w.t
    nums, born, x, y = w.get("num"), w.get("born"), w.get("x"), w.get("y")
    energy = w.e[: w.n][w.a[0, : w.n] == f.PRED].copy()
    young, old = eligible(t0, born, x, y, energy)
    if not len(young):
        return "none"
    k = min(max(1, len(young) // 2), len(old))
    given, taken = rng.permutation(young)[:k], rng.permutation(old)[:k]
    pairs = kin_near(sim, old, young, nums, born, x, y, t0)
    gift, cost = sim.fork(), sim.fork()
    shift(gift, given, GIFT)
    shift(cost, taken, -GIFT)
    out = {"step": t0, "predators": int(w.counts()[0]), "prey": int(w.counts()[1]), "eligible newborns": len(young), "eligible adults": len(old),
           "k": int(k), "newborn energy": [float(v) for v in energy[given]], "adult energy": [float(v) for v in energy[taken]],
           "pairs, own descendant, same ancestor": pairs, "marks": {}}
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


def run(runs_dir, policy, seed, forks=FORKS, burn=BURN, window=WINDOW, marks=MARKS, device="cpu"):
    t0 = time.time()
    sim = c.Sim(runs_dir, policy, seed, SCALE, SIGMA, device)
    for _ in range(burn):
        sim.step()
        if 0 in sim.w.counts():
            return {"policy": policy, "seed": seed, "end": "extinct", "forks": [], "seconds": time.time() - t0}
    rng = np.random.default_rng([seed, 41])
    out, waits = [], 0
    while len(out) < forks:
        r = one_fork(sim, rng, window, marks)
        if isinstance(r, dict) and "extinct" in r:  # forks finished before stay counted; this one and later ones are lost
            return {"policy": policy, "seed": seed, "end": "extinct", "forks": out, "lost fork": r, "seconds": time.time() - t0}
        if r == "none":
            sim.step()
            waits += 1
            if 0 in sim.w.counts():
                return {"policy": policy, "seed": seed, "end": "extinct", "forks": out, "seconds": time.time() - t0}
            continue
        out.append(r)
    return {"policy": policy, "seed": seed, "end": "done", "forks": out, "waits": waits, "seconds": time.time() - t0}
