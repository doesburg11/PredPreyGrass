"""What would it be worth to a gatherer to chase a neighbour off its grass? Measured in the existing world of restrained_grazing_map, in the one
layout where restraint was kept (8 patches per cluster, spacing 270, children near the parent). Nobody chases here: we move or remove one
neighbour by hand and count births. Nothing evolves.

Per trial, in a settled population that stops grazing at 0.55: one gatherer with cluster-mates becomes the "intruder" with stop level `level`
(0.55: as restrained as the rest). From the same state and random stream:
  stay   it stays
  away   it is put 270 away (one cluster spacing) in a random direction, once, and may walk back
  gone   it is taken out of the world for good: the most any chasing can achieve
Counted over 10,000 steps (a remaining life is about 3,000): births of the intruder's nearest cluster-mate (the "chaser") and of its other
cluster-mates.

Reading fixed before the full run (only a pilot of 8 trials was seen). Defence deserves the next step, a small evolving trial, if for an intruder at
0.45 or at 0.2 (1) putting it away once gives the chaser more births than the chase costs it (95% interval above the cost of a short chase), and
(2) this is worth more against an over-grazer than against a restrained neighbour (interval above 0); otherwise chasing would thin out neighbours,
not protect restraint. Cost of a chase, in births: walking there and back, and the food missed meanwhile, over the energy a birth takes (3).

    .conda/bin/python research_notes/defended_grazing/check.py [--burnins 100 --trials 16 --workers 24] --out <file.json.gz>
    .conda/bin/python research_notes/defended_grazing/check.py --read research_notes/defended_grazing/trials.json.gz
"""
import argparse
import gzip
import json
import math
import multiprocessing as mp
import time

import numpy as np

from predpreygrass.evolutionary.continuous_space.restrained_grazing_map import fast
from predpreygrass.evolutionary.continuous_space.restrained_grazing_map.layout import RESIDENT, boot, burned, config, stream, switched

WORLD = (8, 270, False, "own")
LEVELS = (RESIDENT, 0.45, 0.2)
HORIZON = 10_000
AWAY = 270.0
LOOK_TRIALS, LOOKS = 4, (100, 500, 2_000)  # steps after which we look whether the intruder is (back) in the cluster
BASE_SEED = 12_000_000_000  # not used by the earlier stages (10 and 11 billion)


def wrap(d, size):
    return (d + size / 2) % size - size / 2


def moved(st, j, angle):
    a = [q.copy() for q in st["agents"]]
    a[0][j] = (a[0][j] + AWAY * math.cos(angle)) % st["cfg"].width
    a[1][j] = (a[1][j] + AWAY * math.sin(angle)) % st["cfg"].height
    return {**st, "agents": tuple(a)}


def without(st, j):
    return {**st, "agents": tuple(np.delete(q, j) for q in st["agents"])}


def task(args):
    b, trials = args
    seed = BASE_SEED + 1000 * b
    cfg = config(WORLD, (RESIDENT, 0.2))
    st = burned(cfg, seed)
    if st is None:
        return []
    x, y = st["agents"][:2]
    grp = fast.clusters(st, 2 * cfg.cluster_spread)
    size = {g: int((grp == g).sum()) for g in set(grp.tolist()) if g >= 0}
    can = np.flatnonzero([g >= 0 and size[g] > 1 for g in grp])
    out = []
    for q in range(trials):
        ts = seed + 1 + q
        rng = np.random.default_rng(ts)
        j, angle = int(rng.choice(can)), float(rng.uniform(0, 2 * math.pi))
        mates = np.flatnonzero((grp == grp[j]) & (np.arange(len(x)) != j))
        d = np.hypot(wrap(x[mates] - x[j], cfg.width), wrap(y[mates] - y[j], cfg.height))
        chaser = int(mates[np.argmin(d)])
        others = [int(m) for m in mates if m != chaser]
        rec = {"b": b, "mates": len(mates), "n": len(x), "dist": float(d.min())}
        for level in LEVELS:
            s0 = switched(st, j, level)
            for tag, s in (("stay", s0), ("away", moved(s0, j, angle)), ("gone", without(s0, j))):
                o = fast.run(s, HORIZON, stream(ts), track=True)
                at = (lambda i: i - (i > j)) if tag == "gone" else (lambda i: i)
                rec[f"{level}_{tag}"] = {
                    "chaser": int(o["nb"][at(chaser)]),
                    "others": float(np.mean([o["nb"][at(i)] for i in others])) if others else None,
                    "self": None if tag == "gone" else int(o["nb"][j]),
                    "life": int(o["died"][at(chaser)]),
                }
                if tag != "gone" and q < LOOK_TRIALS:  # type 1 marks the intruder and its descendants
                    c = st["grass"][5] == grp[j]
                    gx0, gy0 = st["grass"][0][c], st["grass"][1][c]
                    back = []
                    for t in LOOKS:
                        p = fast.run(s, t, stream(ts))["agents"]
                        who = p[4] == 1
                        near = np.hypot(wrap(p[0][who][:, None] - gx0, cfg.width), wrap(p[1][who][:, None] - gy0, cfg.height))
                        back.append(None if not who.any() else bool((near <= 2 * cfg.cluster_spread).any()))
                    rec[f"{level}_{tag}"]["in_cluster"] = back
        out.append(rec)
    return out


def main():
    ap = argparse.ArgumentParser()
    for k, v in (("burnins", 100), ("trials", 16), ("workers", 24)):
        ap.add_argument(f"--{k}", type=int, default=v)
    ap.add_argument("--out")
    ap.add_argument("--read", help="only report on saved trials")
    a = ap.parse_args()
    if a.read:
        return report(json.load(gzip.open(a.read, "rt")))
    if not a.out:
        ap.error("--out or --read is needed")
    t0 = time.time()
    with mp.get_context("spawn").Pool(a.workers) as pool:
        # small tasks: each worker burns in its own population
        rows = [r for r in pool.imap_unordered(task, [(b, a.trials) for b in range(a.burnins)]) if r]
    rows.sort(key=lambda r: r[0]["b"])
    json.dump(rows, gzip.open(a.out, "wt"))
    report(rows)
    print(f"{time.time() - t0:.0f} s")


def report(rows):
    flat = [r for u in rows for r in u]
    print(f"{len(rows)} populations, {len(flat)} trials; gatherers {np.mean([r['n'] for r in flat]):.0f}, cluster-mates {np.mean([r['mates'] for r in flat]):.1f}")
    cens = sum(r[f"{v}_{t}"]["life"] < 0 for r in flat for v in LEVELS for t in ("stay", "away", "gone"))
    print(f"chasers still alive at the end of a run: {cens} of {9 * len(flat)}")
    f = lambda c: f"{c[0]:+.2f} ({c[1]:+.2f} to {c[2]:+.2f})"
    for v in LEVELS:
        for t in ("gone", "away"):
            for who in ("chaser", "others"):
                units = [[r[f"{v}_{t}"][who] - r[f"{v}_stay"][who] for r in u if r[f"{v}_stay"][who] is not None] for u in rows]
                print(f"level {v}: {t} - stay, births of {who:6s} {f(boot(units))}")
        for t in ("gone", "away"):
            u = [[r[f"{v}_{t}"]["chaser"] - r[f"{v}_stay"]["chaser"] - r[f"{RESIDENT}_{t}"]["chaser"] + r[f"{RESIDENT}_stay"]["chaser"] for r in q] for q in rows]
            print(f"level {v}: {t}: worth more to the chaser than with a restrained neighbour {f(boot(u))}")
        u = [[r[f"{v}_away"]["self"] - r[f"{v}_stay"]["self"] for r in q] for q in rows]
        print(f"level {v}: births of the intruder, away - stay {f(boot(u))}")
        for t in ("stay", "away"):
            look = [[r[f"{v}_{t}"]["in_cluster"][i] for r in flat if "in_cluster" in r[f"{v}_{t}"]] for i in range(len(LOOKS))]
            look = [np.mean([bool(z) for z in l]) for l in look]
            print(f"level {v}: {t}: in the cluster after {LOOKS}: " + " ".join(f"{z:.0%}" for z in look))
    stay = [r[f"{RESIDENT}_stay"] for r in flat if r[f"{RESIDENT}_stay"]["life"] > 0]
    c = config(WORLD)
    intake = c.resting_cost + sum(q["chaser"] for q in stay) * c.birth_cost / sum(q["life"] for q in stay)  # a lower bound: no walking counted
    for d in (60, AWAY):
        cost = 2 * d / c.speed * (c.speed * c.speed_cost + intake) / c.birth_cost
        print(f"cost of chasing over {d:.0f} and walking back: {2 * d / c.speed:.0f} steps, {cost:.2f} births")
    print("births of a chaser in its remaining life, intruder staying:", *(f"{v}: {np.mean([r[f'{v}_stay']['chaser'] for r in flat]):.2f}" for v in LEVELS),
          "| remaining life", f"{np.mean([q['life'] for q in stay]):.0f} steps | births of the intruder, stay / away:",
          *(f"{v}: {np.mean([r[f'{v}_stay']['self'] for r in flat]):.2f} / {np.mean([r[f'{v}_away']['self'] for r in flat]):.2f}" for v in LEVELS))


if __name__ == "__main__":
    main()
