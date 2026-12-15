"""Kin-only forks (PREREG_KIN_FORKS.md): does an old predator that gives only to young it recognises as kin end up with more living
descendants than when it gives nothing, and more than when it gives the same gifts to any young predator?

World: KS-04's world (humanlike ageing, fertility to 50, predators inheriting their moving network, prey frozen), nobody helping, so a
single helper is rare (the level-1 case). Best case first (the user's choice, 2026-12-15): full recognition, kin = every descendant of
the helper's grandmother (children, grandchildren, siblings, nieces and nephews, cousins; with asexual inheritance they carry nearly the
same genes), receivers of any age below YOUNG_MAX years, within REACH cells (Chebyshev; the predators' view is 3).
After a burn-in, rounds of forks: up to FOCALS predators aged HELPER_AGE or more (energy above RESERVE, spaced apart) are chosen; for
each, two copies of the world run WINDOW steps beside the unchanged base:
  kin   the focal, each step, gives GIFT energy to one kin receiver within reach, chosen at random; no kin in reach, no gift;
  any   on the same condition (at least one kin receiver within reach), the focal gives the same gift to one random receiver within
        reach, kin or not; so both copies give on matching steps and differ (as far as their states allow) only in who receives.
Outcome per focal and copy: living members of its family (descendants of its grandmother, the focal not counted) at the end of the
window, copy minus base. Its own living descendants are recorded too (described). Gifts never take the giver below RESERVE.
"""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from . import competition as c
from . import fast_world as f
from . import ks04

GIFT, HELPER_AGE, WINDOW, FOCALS, SPACING = 2.5, 50.0, 200, 8, 45
REACH, YOUNG_MAX = 10, 30.0  # 21 x 21 cells; receivers younger than 30 years
BURN, ROUNDS, GAP = 4000, 4, 500  # steps before the first round; rounds per world; base steps between rounds
HORIZONS = (50, 100, 200)  # living descendants are also recorded at these window steps (described)
RULES = ("kin", "any")


class ForkSim(ks04.KinSim):
    """KS-04's world with fixed rules: nobody helps, except predators listed in `rule` (number -> "kin" or "any")."""

    def __init__(self, runs_dir, policy, seed, device="cpu", **world):
        super().__init__(runs_dir, policy, seed, "kin", device=device, **world)
        self.rule = {}
        self.stats = {}  # focal number -> gifts, gifts to true kin, energy given

    def fork(self):
        new = super().fork()
        new.rule, new.stats = dict(self.rule), {k: dict(v) for k, v in self.stats.items()}
        return new

    def inherit(self):  # no help traits in use; nothing to inherit
        pass

    def help(self):
        if not self.rule:
            return 0
        w, now = self.w, self.w.t
        a = w.a[:, : w.n]
        pred = np.flatnonzero(a[0] == f.PRED)
        years = (now - a[8, pred]) / f.STEPS_PER_YEAR
        young = pred[years < YOUNG_MAX]
        cell = {}
        for i in young:
            cell.setdefault((int(a[2, i]), int(a[3, i])), []).append(i)
        G, gifts = w.g.shape[1], 0
        for i in pred:
            num = int(a[1, i])
            rule = self.rule.get(num)
            if rule is None or w.e[i] <= ks04.RESERVE:
                continue
            x, y = int(a[2, i]), int(a[3, i])
            V = REACH
            near = [j for u in range(x - V, x + V + 1) for v in range(y - V, y + V + 1)
                    if 0 <= u < G and 0 <= v < G for j in cell.get((u, v), ()) if j != i]
            root = family_root(self, num)
            family = [j for j in near if descends(self, int(a[1, j]), root)]
            if not family:  # both rules give only when kin are within reach
                continue
            if rule == "kin":
                near = family
            if not near:
                continue
            near.sort(key=lambda j: int(a[1, j]))  # same order in every copy
            j = near[int(f._uniform(a[f.KEY, i], now, 3001) * len(near))]
            amount = min(GIFT, w.e[i] - ks04.RESERVE)
            s = self.stats.setdefault(num, {"gifts": 0, "gifts to family": 0, "gifts to own descendants": 0, "energy given": 0.0})
            s["gifts"] += 1
            s["gifts to family"] += descends(self, int(a[1, j]), family_root(self, num))
            s["gifts to own descendants"] += descends(self, int(a[1, j]), num)
            s["energy given"] += float(amount)
            gifts += 1
            w.e[i] -= amount
            w.e[j] += amount
            w.g[f.PRED, x, y] = w.e[i]
            w.g[f.PRED, a[2, j], a[3, j]] = w.e[j]
        return gifts



def family_root(sim, n):
    """The helper's grandmother (or its mother, or itself, where the tree goes back less far)."""
    for _ in range(2):
        m = sim.tree[n][0]
        if m < 0:
            break
        n = m
    return n


def descends(sim, m, root):
    """True if predator m descends from root (m itself not counted as its own descendant)."""
    m = sim.tree[m][0]
    while m >= 0 and m != root:
        m = sim.tree[m][0]
    return m == root


def living_descendants(sim, n, skip=None):
    """Living predators that descend from n (any generation), `skip` (the focal) not counted."""
    return sum(descends(sim, m, n) for m in map(int, sim.w.get("num")) if m != skip)


def one_round(sim, rng):
    """Returns (results, status): per focal, living descendants per copy minus base at each horizon, and the focal's gifts."""
    w = sim.w
    num, born = w.get("num"), w.get("born")
    e = w.e[: w.n][w.a[0, : w.n] == f.PRED]
    years = (w.t - born) / f.STEPS_PER_YEAR
    ok = np.flatnonzero((years >= HELPER_AGE) & (e > ks04.RESERVE))
    if not len(ok):  # keep the registered round times: the base still runs the window
        for _ in range(WINDOW):
            sim.step()
            if 0 in sim.w.counts():
                return [], "extinct"
        return [], "no helpers"
    x, y = w.get("x"), w.get("y")
    chosen = ok[c.spaced(x[ok], y[ok], SPACING, rng)][:FOCALS]
    focals = [int(num[q]) for q in chosen]
    copies = {}
    for n in focals:
        for r in RULES:
            s = sim.fork()
            s.rule = {n: r}
            copies[(n, r)] = s
    out = {n: {"num": n, "age": float(years[q]), "energy": float(e[q])} for n, q in zip(focals, chosen)}
    for t in range(1, WINDOW + 1):
        for s in (sim, *copies.values()):
            s.step()
            if 0 in s.w.counts():
                return [], "extinct"
        if t in HORIZONS:
            root = {n: family_root(sim, n) for n in focals}
            base = {n: (living_descendants(sim, root[n], n), living_descendants(sim, n)) for n in focals}
            for (n, r), s in copies.items():
                out[n][f"{r} minus none, family, {t}"] = living_descendants(s, root[n], n) - base[n][0]
                out[n][f"{r} minus none, own, {t}"] = living_descendants(s, n) - base[n][1]
                if t == WINDOW:
                    out[n]["base family"], out[n]["base own"] = base[n]
    for (n, r), s in copies.items():
        st = s.stats.get(n, {"gifts": 0, "gifts to family": 0, "gifts to own descendants": 0, "energy given": 0.0})
        out[n].update({f"{r} {k}": v for k, v in st.items()})
    return list(out.values()), "done"


def run(runs_dir, policy, seed, device="cpu", burn=BURN, rounds=ROUNDS, gap=GAP):
    sim = ForkSim(runs_dir, policy, seed, device=device)
    for t in range(burn):
        sim.step()
        if 0 in sim.w.counts():
            return {"policy": policy, "seed": seed, "end": "extinct", "step": sim.w.t, "focals": [], "status": []}
    rng, focals, status = np.random.default_rng([seed, 43]), [], []
    for k in range(rounds):
        res, st = one_round(sim, rng)
        status.append(st)
        focals += [{**r, "round": k} for r in res]
        if st == "extinct":  # the whole world is then excluded from the tests (no outcome-dependent censoring)
            return {"policy": policy, "seed": seed, "end": "extinct", "step": sim.w.t, "focals": focals, "status": status}
        for _ in range(gap):
            sim.step()
            if 0 in sim.w.counts():
                return {"policy": policy, "seed": seed, "end": "extinct", "step": sim.w.t, "focals": focals, "status": status}
    return {"policy": policy, "seed": seed, "end": "step limit", "predators": int(sim.w.counts()[0]), "focals": focals,
            "status": status}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs-dir", required=True)
    ap.add_argument("--policy", type=int, default=43)
    ap.add_argument("--seed", type=int, default=41)
    ap.add_argument("--burn", type=int, default=BURN)
    ap.add_argument("--rounds", type=int, default=1)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    r = run(a.runs_dir, a.policy, a.seed, burn=a.burn, rounds=a.rounds)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(a.out, "wt") as fh:
        fh.write(json.dumps(r) + "\n")


if __name__ == "__main__":
    main()
