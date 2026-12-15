"""Registered runs and tests of the kin-only forks (PREREG_KIN_FORKS.md)."""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from .predator_runs import flip_p, interval
from .simulation import run_jobs

POLICIES, SEEDS, FIRST_SEED = (43, 44, 45, 46, 47), 4, 9000
ALPHA, MIN_POLICIES, MIN_WORLDS = 0.05, 4, 18
END = 200  # window step of the primary outcome


def seed_of(policy, i):
    return FIRST_SEED + 100 * POLICIES.index(policy) + i


def jobs(seeds=range(SEEDS)):
    return [(k, i) for i in seeds for k in POLICIES]


def one(job):
    from . import kin_forks

    runs, (k, i) = job
    return {"i": i, **kin_forks.run(runs, k, seed_of(k, i))}


def per_world(rows, measure):
    """{(policy, i): mean over the world's focals of measure(focal)}; worlds without focals are left out."""
    out = {}
    for r in rows:
        if r["end"] != "step limit":  # a world where any copy died out is excluded entirely
            continue
        v = [measure(x) for x in r["focals"]]
        if v:
            out[(r["policy"], r["i"])] = float(np.mean(v))
    return out


def kin_minus_none(x, who="family", t=END):
    return x[f"kin minus none, {who}, {t}"]


def kin_minus_any(x, who="family", t=END):
    return x[f"kin minus none, {who}, {t}"] - x[f"any minus none, {who}, {t}"]


def summary(d, need):
    if len(d) < need:
        return {"valid": False, "worlds": len(d)}
    x = list(d.values())
    by = {str(k): float(np.mean([v for q, v in d.items() if q[0] == k])) for k in POLICIES if any(q[0] == k for q in d)}
    return {"valid": True, "worlds": len(d), "mean": float(np.mean(x)), "interval": interval(x), "p": flip_p(x), "by_policy": by,
            "policies": sum(v > 0 for v in by.values()), "right_way": bool(np.mean(x) > 0)}


def judge(rows, stopped=False):
    seeds = range(SEEDS // 2 if stopped else SEEDS)
    if sorted((r["policy"], r["i"]) for r in rows) != sorted(jobs(seeds)) or any(r["seed"] != seed_of(r["policy"], r["i"]) for r in rows):
        raise ValueError("not the registered design")
    need = MIN_WORLDS * len(seeds) // SEEDS
    tests = {"F1 kin-only giving raises family": summary(per_world(rows, kin_minus_none), need),
             "F2 kin-only beats giving to anyone": summary(per_world(rows, kin_minus_any), need)}
    order = sorted(tests, key=lambda q: tests[q].get("p", 1.0))
    still = True
    for rank, name in enumerate(order):
        t = tests[name]
        if stopped:
            t.update(p=1.0, stopped_halfway=True)
        t["p_holm"] = min(1.0, max([tests[q]["p_holm"] for q in order[:rank]] + [t.get("p", 1.0) * (len(order) - rank)]))
        still = still and t["p_holm"] < ALPHA
        ok = t["valid"] and still and t["right_way"] and t["interval"][0] > 0 and t["policies"] >= MIN_POLICIES
        t["verdict"] = "not met" if stopped else "invalid" if not t["valid"] else "met" if ok else "not met"
    return {"worlds complete": sum(r["end"] == "step limit" for r in rows), "focals": sum(len(r["focals"]) for r in rows),
            **tests, "described": describe(rows)}


def describe(rows):
    d = {}
    for who in ("family", "own"):
        for t in (50, 100, 200):
            d[f"kin minus none, {who}, {t}"] = summary(per_world(rows, lambda x: kin_minus_none(x, who, t)), 1).get("mean")
            d[f"any minus none, {who}, {t}"] = summary(per_world(rows, lambda x: x[f"any minus none, {who}, {t}"]), 1).get("mean")
    f = [x for r in rows for x in r["focals"]]
    if f:
        for r in ("kin", "any"):
            for k in ("gifts", "gifts to family", "gifts to own descendants", "energy given"):
                d[f"{r} {k} per focal"] = float(np.mean([x[f"{r} {k}"] for x in f]))
        d["share of focals giving at least once, kin"] = float(np.mean([x["kin gifts"] > 0 for x in f]))
        d["focal age"] = float(np.mean([x["age"] for x in f]))
        d["base family"] = float(np.mean([x["base family"] for x in f]))
        given = [x for x in f if x["kin gifts"] > 0]
        if given:
            d["kin minus none, family, focals that gave"] = float(np.mean([kin_minus_none(x) for x in given]))
    d["rounds not done"] = sum(s != "done" for r in rows for s in r["status"])
    return d


def futile(rows):
    """Halfway (2 of 4 seeds): stop if F1 points the wrong way, or too few worlds with focals are left to reach MIN_WORLDS."""
    d = per_world(rows, kin_minus_none)
    lost = len(rows) - len(d)
    return (not d or np.mean(list(d.values())) <= 0) or SEEDS * len(POLICIES) - lost < MIN_WORLDS


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs-dir", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=7)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    saved = a.out / "runs.jsonl.gz"
    if (a.out / "verdict.json").exists():
        raise FileExistsError(a.out / "verdict.json")
    old = [json.loads(x) for x in gzip.open(saved, "rt")] if saved.exists() else []
    rows, stopped = [], False
    for batch in (jobs(range(SEEDS // 2)), jobs(range(SEEDS // 2, SEEDS))):
        new = [r for r in old if (r["policy"], r["i"]) in set(batch)]
        if not new:
            new = run_jobs(one, [(a.runs_dir, j) for j in batch], a.workers)
            with gzip.open(saved, "at") as fh:
                fh.writelines(json.dumps(r) + "\n" for r in new)
        rows += new
        print(len(rows), "worlds done", flush=True)
        if len(rows) == len(batch) and futile(rows):
            print("stopped halfway")
            stopped = True
            break
    v = judge(rows, stopped)
    (a.out / "verdict.json").write_text(json.dumps(v, indent=1))
    print(json.dumps(v, indent=1))


if __name__ == "__main__":
    main()
