"""M0 exploration (not a test): how many predators does a smaller world hold, do they persist, and how fast do neutral lineages fix?

The world is the keyed discrete world of eco_evolutionary_kin_selection (original rules, no ageing), predators inheriting their moving
network (sigma 0.03, trained start), prey on a frozen trained policy. Every founder predator is a neutral marker: its lineage fixes when
all living predators descend from it. Recorded every `every` steps: predators, prey, founder lineages alive, mean age of mothers at birth.
"""
import argparse
import gzip
import json
import time
from pathlib import Path

import numpy as np

from ..eco_evolutionary_kin_selection import competition as c
from ..eco_evolutionary_kin_selection import fast_world as f


def run(runs_dir, policy, seed, scale, steps, every=50, scatter=False, device="cpu"):
    sim = c.Sim(runs_dir, policy, seed, scale, 0.03, device, scatter=scatter)
    root = {n: n for n in sim.tree}  # predator number -> founder number
    rows, fixed, t0, ages = [], None, time.time(), []
    for t in range(1, steps + 1):
        sim.step()
        w = sim.w
        a = w.a[:, : w.n]
        for i in np.flatnonzero((a[0] == f.PRED) & (a[8] == w.t)):
            m = int(a[6, i])
            root[int(a[1, i])] = root[m]
            ages.append(w.t - sim.tree[m][1] if m in sim.tree else np.nan)
        k = w.counts()
        if 0 in k:
            rows.append({"t": t, "predators": k[0], "prey": k[1]})
            return {"scale": scale, "seed": seed, "policy": policy, "scatter": scatter, "end": "extinct", "step": t, "rows": rows,
                    "fixed": fixed, "seconds": time.time() - t0}
        lines = len({root[int(n)] for n in w.get("num")})
        if lines == 1 and fixed is None:
            fixed = t
        if t % every == 0:
            rows.append({"t": t, "predators": k[0], "prey": k[1], "lineages": lines,
                         "mother age": float(np.nanmean(ages)) if ages else None, "births": len(ages)})
            ages = []
    return {"scale": scale, "seed": seed, "policy": policy, "scatter": scatter, "end": "step limit", "rows": rows, "fixed": fixed,
            "seconds": time.time() - t0}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs-dir", required=True)
    ap.add_argument("--policy", type=int, default=43)
    ap.add_argument("--seed", type=int, default=41)
    ap.add_argument("--scale", type=int, default=2)
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    r = run(a.runs_dir, a.policy, a.seed, a.scale, a.steps)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(a.out, "wt") as fh:
        fh.write(json.dumps(r) + "\n")
    last = r["rows"][-1]
    print(a.scale, r["end"], r.get("step"), "fixed", r["fixed"], "s", round(r["seconds"]), last, flush=True)


if __name__ == "__main__":
    main()
