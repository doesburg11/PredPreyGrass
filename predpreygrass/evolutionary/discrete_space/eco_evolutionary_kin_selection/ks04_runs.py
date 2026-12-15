"""Registered runs and tests of KS-04 stage 1 (PREREG_KS04.md): help traits evolving in four arms on the same seeds."""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from .predator_runs import flip_p, interval
from .simulation import run_jobs

POLICIES, SEEDS, FIRST_SEED, ARMS = (43, 44, 45, 46, 47), 4, 8000, ("kin", "random", "sham", "scatter")
STEPS, LAST = 20000, 4000  # run length; the final value of a measure is its mean over the last LAST steps
ALPHA, MIN_POLICIES, MIN_PAIRS = 0.05, 4, 18
MAX_LEAK = 0.10  # random cue: P(mark | kin) - P(mark | not kin) must stay below this, or T2 is invalid


def seed_of(policy, i):
    return FIRST_SEED + 100 * POLICIES.index(policy) + i


def jobs(seeds=range(SEEDS)):
    return [(arm, k, i) for i in seeds for k in POLICIES for arm in ARMS]


def one(job):
    from . import ks04

    runs, (arm, k, i) = job
    return {"i": i, **ks04.run(runs, k, seed_of(k, i), arm, steps=STEPS, device="cpu")}


def final(run, key):
    rows = [r for r in run["rows"] if r["t"] > STEPS - LAST]
    return float(np.mean([r[key] for r in rows])) if run["end"] == "step limit" and rows else None


def gift(run):
    """Mean gift size a predator would give (mean of g_kin and g_other), at the end."""
    a, b = final(run, "mean g_kin"), final(run, "mean g_other")
    return None if a is None else (a + b) / 2


def paired(cell, arm_a, arm_b, measure, sign=1):
    """Per (policy, seed): measure(arm_a run) - measure(arm_b run); pairs with a missing value in either arm are dropped."""
    out = {}
    for (k, i) in {(k, i) for (_, k, i) in cell}:
        x, y = measure(cell[(arm_a, k, i)]), measure(cell[(arm_b, k, i)])
        if x is not None and y is not None:
            out[(k, i)] = sign * (x - y)
    return out


def summary(d, need):
    if len(d) < need:
        return {"valid": False, "pairs": len(d)}
    x = list(d.values())
    by = {str(k): float(np.mean([v for q, v in d.items() if q[0] == k])) for k in POLICIES if any(q[0] == k for q in d)}
    return {"valid": True, "pairs": len(d), "mean": float(np.mean(x)), "interval": interval(x), "p": flip_p(x), "by_policy": by,
            "policies": sum(v > 0 for v in by.values()), "right_way": bool(np.mean(x) > 0)}


def complete(r):
    """A run counts for T3 if it reached the step limit and none of its withhold copies died out."""
    return r["end"] == "step limit" and "extinct" not in r.get("withhold status", []) and bool(r.get("withhold"))


def costly(cell, need, key="surviving children lost", young=False):
    """T3: in the kin arm, surviving own children a helper lost by helping (its own withhold copy minus base), mean per run, then
    over runs. `young`: only focals younger than 50 (described)."""
    pick = (lambda w: w["age"] < 50) if young else (lambda w: True)
    per = [float(np.mean(v)) for q, r in cell.items() if q[0] == "kin" and complete(r)
           for v in [[w[key] for w in r["withhold"] if pick(w)]] if v]
    if len(per) < need:
        return {"valid": False, "runs": len(per)}
    focals = [w for q, r in cell.items() if q[0] == "kin" and complete(r) for w in r["withhold"]]
    return {"valid": True, "runs": len(per), "focals": len(focals), "mean": float(np.mean(per)), "interval": interval(per), "p": flip_p(per),
            "right_way": bool(np.mean(per) > 0), "policies": None,
            "share of focals younger than 50": float(np.mean([w["age"] < 50 for w in focals])) if focals else None}


def judge(rows, stopped=False):
    seeds = range(SEEDS // 2 if stopped else SEEDS)
    want = set(jobs(seeds))
    cell = {(r["arm"], r["policy"], r["i"]): r for r in rows}
    if set(cell) != want or len(rows) != len(want) or any(r["seed"] != seed_of(r["policy"], r["i"]) for r in rows):
        raise ValueError("not the registered design")
    need = MIN_PAIRS * len(seeds) // SEEDS
    alive = {arm: sum(r["end"] == "step limit" for q, r in cell.items() if q[0] == arm) for arm in ARMS}
    t2 = summary(paired(cell, "kin", "random", lambda r: final(r, "kin minus other")), need)
    within = [x for q, r in cell.items() if q[0] == "kin" for x in [final(r, "kin minus other")] if x is not None]
    t2["kin arm g_kin - g_other"] = {"mean": float(np.mean(within)), "interval": interval(within)} if within else None
    leak = cue_leak(cell)
    t2["random cue leak"] = leak
    if t2["valid"] and (leak is None or abs(leak) >= MAX_LEAK):
        t2["valid"] = False
    if t2["valid"] and t2["kin arm g_kin - g_other"]["interval"][0] <= 0:
        t2["right_way"] = False  # kin must also get more than others within the kin arm (interval above 0)
    tests = {"T1 help above drift": summary(paired(cell, "kin", "sham", gift), need), "T2 recognition used": t2,
             "T3 help costs the helper": costly(cell, need)}
    order, still = sorted(tests, key=lambda q: tests[q].get("p", 1.0)), True
    for rank, name in enumerate(order):
        t = tests[name]
        if stopped:
            t.update(p=1.0, stopped_halfway=True)
        t["p_holm"] = min(1.0, max([tests[q]["p_holm"] for q in order[:rank]] + [t.get("p", 1.0) * (len(order) - rank)]))
        still = still and t["p_holm"] < ALPHA
        enough = t.get("policies") is None or t["policies"] >= MIN_POLICIES
        t["verdict"] = "not met" if stopped else "invalid" if not t["valid"] else "met" if still and t["right_way"] and enough else "not met"
    out = {"runs complete per arm": alive, **tests}
    out["described"] = describe(cell)
    return out


def cue_leak(cell):
    """Random arm, last LAST steps pooled: P(applied mark | true kin) - P(applied mark | not kin)."""
    rows = [x for q, r in cell.items() if q[0] == "random" and r["end"] == "step limit" for x in r["rows"] if x["t"] > STEPS - LAST]
    n, nk = sum(x["encounters"] for x in rows), sum(x["encounters true kin"] for x in rows)
    m, mk = sum(x["applied mark"] for x in rows), sum(x["applied mark true kin"] for x in rows)
    return float(mk / nk - (m - mk) / (n - nk)) if nk and n > nk else None


def describe(cell):
    d = {}
    for arm in ARMS:
        runs = [r for q, r in cell.items() if q[0] == arm and r["end"] == "step limit"]
        d[arm] = {key: float(np.mean([final(r, key) for r in runs])) if runs else None
                  for key in ("mean onset", "mean g_kin", "mean g_other", "share helping", "kin minus other", "predators", "prey")}
    d["onset, kin minus sham (paired)"] = summary(paired(cell, "kin", "sham", lambda r: final(r, "mean onset")), 1)
    d["onset, kin minus random (paired)"] = summary(paired(cell, "kin", "random", lambda r: final(r, "mean onset")), 1)
    d["kin minus other, kin minus scatter (paired)"] = summary(paired(cell, "kin", "scatter", lambda r: final(r, "kin minus other")), 1)
    lost = [w for q, r in cell.items() if q[0] == "kin" and complete(r) for w in r["withhold"]]
    if lost:
        for key in ("own children lost", "descendants lost"):
            d[f"kin arm withhold: {key} per focal"] = float(np.mean([w[key] for w in lost]))
    d["kin arm withhold, focals younger than 50"] = costly(cell, 1, young=True)
    d["withhold copies died out (runs)"] = sum("extinct" in r.get("withhold status", []) for r in cell.values())
    return d


def futile(rows):
    """Halfway (2 of 4 seeds per policy): stop if T1 and T2 both point the wrong way (mean paired difference not above 0), or if
    so many runs died out that a test can no longer reach MIN_PAIRS pairs (or T3 its runs) at the end."""
    cell = {(r["arm"], r["policy"], r["i"]): r for r in rows}
    dead = {q for q, r in cell.items() if r["end"] != "step limit"}
    lost_pairs = {other: len({(k, i) for (arm, k, i) in dead if arm in ("kin", other)}) for other in ("sham", "random")}
    lost3 = sum(not complete(r) for q, r in cell.items() if q[0] == "kin")
    total = len(POLICIES) * SEEDS
    if total - max(lost_pairs.values()) < MIN_PAIRS or total - lost3 < MIN_PAIRS:
        return True
    t1 = list(paired(cell, "kin", "sham", gift).values())
    t2 = list(paired(cell, "kin", "random", lambda r: final(r, "kin minus other")).values())
    return (not t1 or np.mean(t1) <= 0) and (not t2 or np.mean(t2) <= 0)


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
        new = [r for r in old if (r["arm"], r["policy"], r["i"]) in set(batch)]
        if not new:
            new = run_jobs(one, [(a.runs_dir, j) for j in batch], a.workers)
            with gzip.open(saved, "at") as fh:
                fh.writelines(json.dumps(r) + "\n" for r in new)
        rows += new
        print(len(rows), "runs done", flush=True)
        if len(rows) == len(batch) and futile(rows):
            print("stopped halfway")
            stopped = True
            break
    v = judge(rows, stopped)
    (a.out / "verdict.json").write_text(json.dumps(v, indent=1))
    print(json.dumps(v, indent=1))


if __name__ == "__main__":
    main()
