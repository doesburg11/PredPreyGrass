"""Exploration, not registered: life history of predators in the keyed world (newborn survival, age at first birth, gaps between births, lifespans).
Used for PORT_KIN_MODELS.md (newborn survival) and the time scale of humanlike ageing. Seeds below 1,000. Prints a summary per policy."""
import argparse

import numpy as np

from . import competition as c


def life_history(runs_dir, policy, seed, scale=4, steps=2000, first=300, last=1000):
    s = c.Sim(runs_dir, policy, seed, scale, 0.03)
    born, died, births = {}, {}, {}
    for t in range(1, steps + 1):
        before = set(s.w.get("num").tolist())
        s.step()
        now = set(s.w.get("num").tolist())
        for n in now - before:
            born[n] = t
            births.setdefault(s.tree[n][0], []).append(t)
        for n in before - now:
            died[n] = t
    coh = [n for n, b in born.items() if first <= b <= last and n in died]
    life = np.array([died[n] - born[n] for n in coh])
    rep = [n for n in coh if n in births]
    q = lambda a: np.percentile(a, [10, 50, 90]).round().tolist()  # noqa: E731
    return {"policy": policy, "seed": seed, "newborns": len(coh), "died within 35 steps (never ate)": float((life <= 35).mean()),
            "died within 70 steps": float((life <= 70).mean()), "ever had a child": len(rep) / len(coh),
            "children per newborn": float(np.mean([len(births.get(n, [])) for n in coh])),
            "age at first birth q10/50/90": q([births[n][0] - born[n] for n in rep]),
            "gap between births q10/50/90": q(np.concatenate([np.diff(births[n]) for n in rep if len(births[n]) > 1])),
            "life of those that reproduce q10/50/90": q([died[n] - born[n] for n in rep]),
            "children of those that reproduce": float(np.mean([len(births[n]) for n in rep]))}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs-dir", required=True)
    a = ap.parse_args()
    for policy, seed in ((43, 31), (45, 32)):
        print(life_history(a.runs_dir, policy, seed))


if __name__ == "__main__":
    main()
