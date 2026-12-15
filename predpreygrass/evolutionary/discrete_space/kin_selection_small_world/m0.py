"""M0, small world (PREREG_M0.md): do predators persist in a 50 x 50 PPG world, can enough growth trials of rare neutral lineages run in
one night to detect a modest difference in growth, and are neighbours related when newborns stay near their mother (and not when they
are placed at random)?

World: the keyed discrete world of eco_evolutionary_kin_selection at scale 2 (50 x 50), original rules (no ageing), predators inheriting
their moving network (sigma 0.03, trained start), prey on a frozen trained policy. Nothing helps anyone.

Growth trials (the user's choice, 2026-12-15: the growth of a rare lineage over a fixed time instead of full takeover): every LAUNCH
steps a newborn becomes a neutral marker (keyed choice); its carriers (itself and its descendants) are followed for HORIZON steps, and
their number and the number of predators are recorded at each step in MARKS. Several markers run at once, each with its own carrier set.
Markers still running when the world ends are not counted. Earlier full-takeover trials (Trials) are kept for the description.
Time to the most recent common ancestor of all living predators (TMRCA), every SNAP steps: about how long a neutral takeover takes;
None when the living predators descend from more than one founder.
Relatedness of neighbours: every SNAP steps, for predator pairs within VIEW cells (Chebyshev), the chance that both descend from the same
ancestor alive DEPTH steps earlier, against all pairs: r = (p_near - p_all) / (1 - p_all).
"""
import argparse
import gzip
import json
import time
from pathlib import Path

import numpy as np

from ..eco_evolutionary_kin_selection import competition as c
from ..eco_evolutionary_kin_selection import fast_world as f

SCALE, SIGMA, BURN, STEPS, CAP = 2, 0.03, 1500, 30000, 15000
LAUNCH, HORIZON, MARKS = 150, 750, (150, 300, 750)  # a generation is about 150 steps
SNAP, DEPTH, VIEW = 2500, 500, 3


class Trials:
    """Neutral marker trials run one after another in one world."""

    def __init__(self):
        self.carriers, self.start, self.n0, self.done = None, None, None, []

    def update(self, sim):
        w = sim.w
        a = w.a[:, : w.n]
        born = np.flatnonzero((a[0] == f.PRED) & (a[8] == w.t))
        if self.carriers is not None:
            for i in born:
                if int(a[6, i]) in self.carriers:
                    self.carriers.add(int(a[1, i]))
            living = w.get("num")
            k = sum(int(n) in self.carriers for n in living)
            end = "lost" if k == 0 else "fixed" if k == len(living) else "censored" if w.t - self.start >= CAP else None
            if end:
                self.done.append({"end": end, "steps": w.t - self.start, "n0": self.n0, "t0": self.start})
                self.carriers = None
        if self.carriers is None and len(born):
            i = born[int(f._uniform(int(a[f.KEY, born[0]]), w.t, 7001) * len(born))]
            self.carriers, self.start, self.n0 = {int(a[1, i])}, w.t, w.counts()[0]


class Growth:
    """Neutral markers launched every LAUNCH steps, each followed for HORIZON steps."""

    def __init__(self):
        self.active, self.done = [], []  # active: dicts with carriers, start, n0, marks

    def update(self, sim, launch):
        w = sim.w
        a = w.a[:, : w.n]
        born = np.flatnonzero((a[0] == f.PRED) & (a[8] == w.t))
        mothers = {int(a[1, i]): int(a[6, i]) for i in born}
        living = set(map(int, w.get("num")))
        for m in self.active:
            m["carriers"] |= {n for n, mo in mothers.items() if mo in m["carriers"]}
            age = w.t - m["start"]
            if age in MARKS:
                m["marks"][str(age)] = {"carriers": sum(n in m["carriers"] for n in living), "predators": len(living)}
        finished = [m for m in self.active if w.t - m["start"] >= HORIZON]
        self.done += [{"start": m["start"], "n0": m["n0"], "marks": m["marks"]} for m in finished]
        self.active = [m for m in self.active if w.t - m["start"] < HORIZON]
        if launch and len(born):
            i = born[int(f._uniform(int(a[f.KEY, born[0]]), w.t, 7002) * len(born))]
            self.active.append({"carriers": {int(a[1, i])}, "start": w.t, "n0": len(living), "marks": {}})
        return launch and not len(born)  # True: no newborn this step, try again next step


def relatedness(sim):
    """r of neighbours (within VIEW cells) by shared ancestor DEPTH steps back; None with too few pairs."""
    w = sim.w
    nums, x, y = w.get("num"), w.get("x"), w.get("y")
    if len(nums) < 3:
        return None
    lab = np.array([sim.ancestor(int(n), w.t - DEPTH) for n in nums])
    same = lab[:, None] == lab[None, :]
    near = np.maximum(np.abs(x[:, None] - x[None, :]), np.abs(y[:, None] - y[None, :])) <= VIEW
    off = ~np.eye(len(nums), dtype=bool)
    p_all, pairs = same[off].mean(), near & off
    if pairs.sum() < 10 or p_all >= 1:
        return None
    return float((same[pairs].mean() - p_all) / (1 - p_all))


def tmrca(sim):
    """Steps since the most recent common ancestor of all living predators was born (None: more than one founder line alive)."""
    common = None
    for n in map(int, sim.w.get("num")):
        chain = []
        while n >= 0:
            chain.append(n)
            n = sim.tree[n][0]
        common = set(chain) if common is None else common & set(chain)
        if not common:
            return None
    return int(sim.w.t - max(sim.tree[m][1] for m in common))


def run(runs_dir, policy, seed, scatter, burn=BURN, steps=STEPS, device="cpu"):
    sim = c.Sim(runs_dir, policy, seed, SCALE, SIGMA, device, scatter=scatter)
    trials, growth, rel, mrca, rows, t0 = Trials(), Growth(), [], [], [], time.time()
    pending = False
    for t in range(1, burn + steps + 1):
        sim.step()
        k = sim.w.counts()
        if 0 in k:
            return {"policy": policy, "seed": seed, "scatter": scatter, "end": "extinct", "step": t, "trials": trials.done,
                    "growth": growth.done, "relatedness": rel, "tmrca": mrca, "rows": rows, "seconds": time.time() - t0}
        if t > burn:
            trials.update(sim)
            pending = growth.update(sim, pending or (t - burn) % LAUNCH == 1)
            if (t - burn) % SNAP == 0:
                rel.append(relatedness(sim))
                mrca.append(tmrca(sim))
                rows.append({"t": t, "predators": k[0], "prey": k[1]})
    return {"policy": policy, "seed": seed, "scatter": scatter, "end": "step limit", "trials": trials.done, "growth": growth.done,
            "relatedness": rel,
            "tmrca": mrca, "rows": rows, "open": trials.carriers is not None,
            "open age": (sim.w.t - trials.start) if trials.carriers is not None else None, "seconds": time.time() - t0, "world steps": burn + steps}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs-dir", required=True)
    ap.add_argument("--policy", type=int, default=43)
    ap.add_argument("--seed", type=int, default=41)
    ap.add_argument("--scatter", action="store_true")
    ap.add_argument("--steps", type=int, default=STEPS)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    r = run(a.runs_dir, a.policy, a.seed, a.scatter, steps=a.steps)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(a.out, "wt") as fh:
        fh.write(json.dumps(r) + "\n")


if __name__ == "__main__":
    main()
