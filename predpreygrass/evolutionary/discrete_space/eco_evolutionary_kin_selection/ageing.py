"""First screen for help by predators whose fertility fades (PREREG_AGEING.md). No help gene: only whether help could pay.

World: the keyed world with humanlike ageing (fast_world, `ageing=True`), predators inheriting their network (sigma 0.03, trained start), prey frozen.
At each fork, two copies of the world are made:
  * gift copy: a random half of the newborns (at most NEWBORN steps old) and a random half of the young mothers (20-30 years) get GIFT extra energy;
  * cost copy: a random half of the predators in each age group (with more than GIFT energy) lose GIFT energy.
All three worlds run WINDOW steps. An animal's outcome is its descendants born in the window (children, grandchildren, ...), credited to every
ancestor alive at the fork. The gain of a treated newborn and the loss of a treated older predator are the copy's outcome minus the original's.
These are effects of moving energy, in descendants: not Hamilton's regression b and c, which need a help gene (KS04_HAMILTON.md).
"""
import numpy as np

from . import competition as c
from . import fast_world as f

GIFT, NEWBORN, VIEW = 2.5, 5, 3  # energy moved; newborn age in steps; half-width of the 7 x 7 view
GROUPS = {"20-30": (20, 30), "30-40": (30, 40), "40-50": (40, 50), "50+": (50, 200)}  # ages in years of the predators that lose energy


def credit(sim, nums, t0):
    """Descendants born after t0 (children, grandchildren, ...) of each predator alive at t0 (nums). A birth counts for every
    ancestor alive at t0, also through children that were already born at t0."""
    alive, out = {int(n): k for k, n in enumerate(nums)}, np.zeros(len(nums))
    for n, (m, b) in sim.tree.items():
        if b > t0:
            while m >= 0:
                k = alive.get(m)
                if k is not None:
                    out[k] += 1
                m = sim.tree[m][0]
    return out


def shift(sim, idx, amount):
    """Changes the energy of these predators (indices among the living predators at this moment) and the grid's copy of it."""
    w = sim.w
    where = np.flatnonzero(w.a[0, : w.n] == f.PRED)[idx]
    w.e[where] += amount
    w.g[f.PRED, w.a[2, where], w.a[3, where]] = w.e[where]


def one_fork(sim, window, rng, givers=None, newborns=True):
    """`givers`: age groups that lose energy in the cost copy (None: all, as in the first screen); `newborns`: newborns get gifts too."""
    w = sim.w
    t0 = w.t
    nums, born, x, y = w.get("num"), w.get("born"), w.get("x"), w.get("y")
    energy = w.e[: w.n][w.a[0, : w.n] == f.PRED].copy()
    years = (t0 - born) / f.STEPS_PER_YEAR
    newborn = np.flatnonzero(t0 - born <= NEWBORN)
    given = rng.permutation(newborn)[: len(newborn) // 2]
    mothers = np.flatnonzero((years >= 20) & (years < 30))
    helped = rng.permutation(mothers)[: len(mothers) // 2]
    taken = {}
    for name, (lo, hi) in GROUPS.items():
        group = np.flatnonzero((years >= lo) & (years < hi) & (energy > GIFT))
        taken[name] = (group, rng.permutation(group)[: len(group) // 2])
    # opportunity and cue: newborns (at most 35 steps old) within the view of each predator of 40-50 years, and how many are its descendants
    seen = {}
    for name, young in (("newborns", np.flatnonzero(t0 - born <= 35)), ("mothers", mothers)):
        near = own = 0
        for i in taken["40-50"][0]:
            d = np.maximum(np.abs(x[young] - x[i]), np.abs(y[young] - y[i]))
            for j in young[d <= VIEW]:
                near += 1
                own += sim.ancestor(int(nums[j]), int(born[i])) == nums[i]
        seen[name] = (near, int(own))
    gift, cost = sim.fork(), sim.fork()
    if not newborns:
        given = given[:0]
    shift(gift, np.concatenate([given, helped]), GIFT)
    if givers is not None:
        taken = {k: v if k in givers else (v[0], v[1][:0]) for k, v in taken.items()}
    shift(cost, np.concatenate([v[1] for v in taken.values()]), -GIFT)
    for _ in range(window):
        for s in (sim, gift, cost):
            s.step()
        if any(0 in s.w.counts() for s in (sim, gift, cost)):
            return None
    base, plus, minus = credit(sim, nums, t0), credit(gift, nums, t0), credit(cost, nums, t0)
    out = {"step": t0, "predators": w.counts()[0], "prey": w.counts()[1], "newborns": len(newborn), "given": len(given),
           "gain per newborn": float((plus - base)[given].mean()) if len(given) else None,
           "spill per untreated newborn": float((plus - base)[np.setdiff1d(newborn, given)].mean()) if newborns and len(newborn) > len(given) else None,
           "gain per helped mother": float((plus - base)[helped].mean()) if len(helped) else None, "mothers": len(mothers), "helped": len(helped),
           "near 40-50 (newborns up to 35 steps)": seen["newborns"], "near 40-50 (mothers 20-30)": seen["mothers"],
           "predators 40-50": len(taken["40-50"][0]), "predators 40+": int((years >= 40).sum()), "predators 50+": int((years >= 50).sum()), "groups": {}}
    old = years >= 40
    out["energy by age"] = {k: float(np.median(energy[(years >= lo) & (years < hi)])) if ((years >= lo) & (years < hi)).any() else None
                            for k, (lo, hi) in GROUPS.items()}
    out["share of 40+ with energy above 2 gifts"] = float((energy[old] > 2 * GIFT).mean()) if old.any() else None
    out["share of 50+ with energy above 2 gifts"] = float((energy[years >= 50] > 2 * GIFT).mean()) if (years >= 50).any() else None
    for name, (group, treated) in taken.items():
        rest = np.setdiff1d(group, treated)
        out["groups"][name] = {"size": len(group), "treated": len(treated),
                               "loss per treated": float((base - minus)[treated].mean()) if len(treated) else None,
                               "loss per untreated": float((base - minus)[rest].mean()) if len(rest) else None,
                               "descendants per predator (original)": float(base[group].mean()) if len(group) else None}
    return out


def run(runs_dir, policy, seed, scale=8, sigma=0.03, burn=1500, forks=15, window=200, device="cuda", ageing=True, givers=None, newborns=True):
    """`ageing`: True (fertility ends at 50) or the age at which it ends (fast_world.fertility)."""
    sim = c.Sim(runs_dir, policy, seed, scale, sigma, device, ageing=ageing)
    for _ in range(burn):
        sim.step()
        if 0 in sim.w.counts():
            return {"policy": policy, "seed": seed, "end": "extinct", "forks": []}
    rng = np.random.default_rng([seed, 31])
    out = []
    for _ in range(forks):
        r = one_fork(sim, window, rng, givers, newborns)
        if r is None:
            return {"policy": policy, "seed": seed, "end": "extinct", "forks": out}
        out.append(r)
    return {"policy": policy, "seed": seed, "end": "step limit", "forks": out, "old_age_deaths": int(sim.w.events[f.PRED, :, 4].sum())}
