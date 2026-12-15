"""Registered runs and tests of the ageing screens (no help gene): `first` (PREREG_AGEING.md), `old` and `early` (PREREG_AGEING2.md), `isolated` (PREREG_AGEING3.md)."""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from .predator_runs import flip_p, interval
from .simulation import run_jobs

POLICIES = (43, 44, 45, 46, 47)
# per screen: first seed, seeds per policy, forks per run, age group that gives (bears the cost), world setting `ageing`
# In `old` and `early` only the giving group loses energy and only mothers get gifts (no newborn test), so effects do not mix in a copy.
SCREENS = {"first": {"seed": 4000, "seeds": 4, "forks": 15, "giver": "40-50", "ageing": True, "only": False},
           "old": {"seed": 5000, "seeds": 8, "forks": 30, "giver": "50+", "ageing": True, "only": True},
           "early": {"seed": 6000, "seeds": 8, "forks": 30, "giver": "40-50", "ageing": 45.0, "only": True},
           "isolated": {"seed": 7000, "seeds": 8, "forks": 30, "giver": "40-50", "ageing": True, "only": True, "halfway": False}}  # PREREG_AGEING3.md
SETTINGS = {"scale": 8, "sigma": 0.03, "burn": 1500, "window": 200}
FACTOR = 6  # r x b at least twice c, with r about 1/3: b at least 6 c
ALPHA, MIN_POLICIES, MIN_RUNS, MIN_STORE = 0.05, 4, 18, 0.5


def interim(screen):
    """Seeds per policy in the first batch: half (2 of 4 in the first screen, 4 of 8 in the others)."""
    return SCREENS[screen]["seeds"] // 2


def seed_of(policy, i, screen="first"):
    return SCREENS[screen]["seed"] + 100 * POLICIES.index(policy) + i


def jobs(screen="first"):
    return [(k, i) for i in range(SCREENS[screen]["seeds"]) for k in POLICIES]


def one(job):
    from . import ageing

    runs, screen, (k, i) = job
    S = SCREENS[screen]
    only = {"givers": (S["giver"],), "newborns": False} if S["only"] else {}
    out = {"i": i, **ageing.run(runs, k, seed_of(k, i, screen), forks=S["forks"], ageing=S["ageing"], **only, **SETTINGS)}
    return {"screen": screen, **out} if screen != "first" else out


def mean_of(run, key, weight):
    """Mean over a run's forks of a per-fork mean, weighted by the number of animals it covers."""
    v = [(f[key], f[weight]) for f in run["forks"] if f[key] is not None and f[weight]]
    return sum(a * n for a, n in v) / sum(n for _, n in v) if v else None


def loss(run, group):
    v = [(f["groups"][group]["loss per treated"], f["groups"][group]["treated"]) for f in run["forks"] if f["groups"][group]["treated"]]
    return sum(a * n for a, n in v) / sum(n for _, n in v) if v else None


def gain(run, who):
    return mean_of(run, "gain per helped mother", "helped") if who == "mothers" else mean_of(run, "gain per newborn", "given")


def margin(run, who, giver="40-50"):
    """b - FACTOR x c: gain of a helped young mother (or newborn) minus FACTOR times the loss of a predator of the giving age, per GIFT energy."""
    b, c = gain(run, who), loss(run, giver)
    return None if b is None or c is None else b - FACTOR * c


def test(values, need=MIN_RUNS, sign=1):
    v = {q: x for q, x in values.items() if x is not None}
    if len(v) < need:
        return {"valid": False, "runs": len(v)}
    by = {k: float(np.mean([x for q, x in v.items() if q[0] == k])) for k in POLICIES if any(q[0] == k for q in v)}
    x = list(v.values())
    return {"valid": True, "runs": len(v), "mean": float(np.mean(x)), "interval": interval(x), "p": flip_p(x), "by_policy": by,
            "policies": sum(sign * y > 0 for y in by.values()), "right_way": bool(sign * np.mean(x) > 0)}


def judge(rows, stopped=False, screen="first"):
    S = SCREENS[screen]
    SEEDS, giver = S["seeds"], S["giver"]
    MIN_RUNS = round(0.9 * len(POLICIES) * SEEDS)  # 18 of 20 (first), 36 of 40 (old, early)
    want = {(k, i) for k in POLICIES for i in range(interim(screen) if stopped else SEEDS)}
    cell = {(r["policy"], r["i"]): r for r in rows}
    if set(cell) != want or len(rows) != len(want):
        raise ValueError("not the registered design")
    if any(r.get("screen", "first") != screen or r["seed"] != seed_of(r["policy"], r["i"], screen) for r in rows):
        raise ValueError(f"rows of another screen or seed than {screen}")
    ok = {q: r for q, r in cell.items() if r["end"] == "step limit"}
    need = round(MIN_RUNS * len(want) / (len(POLICIES) * SEEDS))
    out = {"S1 viable": {"runs complete": len(ok), "needed": need, "verdict": "met" if len(ok) >= need else "not met"}}
    old = "50+" if giver == "50+" else "40+"
    store = [mean_of(r, f"share of {old} with energy above 2 gifts", f"predators {old}") for r in ok.values()]
    store = [x for x in store if x is not None]
    out["S2 storage"] = {f"share of {old} with more than two gifts": float(np.mean(store)) if store else None, "needed": MIN_STORE,
                         "verdict": "met" if store and np.mean(store) >= MIN_STORE else "not met"}
    tests = {"S3 mothers": test({q: (margin(r, "mothers", giver) if q in ok else None) for q, r in cell.items()}, MIN_RUNS)}
    if not S["only"]:
        tests["S3b newborns"] = test({q: (margin(r, "newborns", giver) if q in ok else None) for q, r in cell.items()}, MIN_RUNS)
    order, still = sorted(tests, key=lambda k: tests[k].get("p", 1.0)), True
    for rank, name in enumerate(order):
        t = tests[name]
        if stopped:
            t.update(p=1.0, stopped_halfway=True)
        t["p_holm"] = min(1.0, max([tests[q]["p_holm"] for q in order[:rank]] + [t.get("p", 1.0) * (len(order) - rank)]))
        still = still and t["p_holm"] < ALPHA
        t["verdict"] = ("not met" if stopped else "invalid" if not t["valid"]
                        else "met" if still and t["right_way"] and t["policies"] >= MIN_POLICIES else "not met")
    out.update(tests)
    out["described"] = describe(list(ok.values()), giver)
    return out


def summary(v):
    """Mean over runs and its 95% interval; None if no run measured it."""
    return [float(np.mean(v)), *interval(v)] if v else None


def describe(runs, giver="40-50"):
    if not runs:
        return {}
    F = [f for r in runs for f in r["forks"]]
    per = lambda f: [x for x in map(f, runs) if x is not None]  # noqa: E731
    d = {"runs": len(runs), "predators": float(np.mean([f["predators"] for f in F])), "prey": float(np.mean([f["prey"] for f in F])),
         "gain per helped mother": summary(per(lambda r: gain(r, "mothers"))),
         "gain per helped newborn": summary(per(lambda r: gain(r, "newborns"))),
         "loss per treated predator, by age": {g: summary(per(lambda r, g=g: loss(r, g))) for g in ("20-30", "30-40", "40-50", "50+")}}
    b, c = np.array(per(lambda r: gain(r, "mothers"))), np.array(per(lambda r: loss(r, giver)))
    if len(b) == len(c) and c.sum() > 0:
        boot = np.random.default_rng(4).integers(0, len(b), (10_000, len(b)))
        cb = c[boot].sum(1)
        d[f"b mothers / c {giver}"] = [float(b.sum() / c.sum()), *(np.quantile(b[boot].sum(1) / cb, [0.025, 0.975]).tolist() if (cb > 0).all() else [None, None])]
    for who in ("newborns", "mothers"):
        key = f"near 40-50 ({'newborns up to 35 steps' if who == 'newborns' else 'mothers 20-30'})"
        near, own, n = sum(f[key][0] for f in F), sum(f[key][1] for f in F), sum(f["predators 40-50"] for f in F)
        d[f"{who} within view per predator of 40-50"] = near / n if n else None
        d[f"share of those that are its own descendants ({who})"] = own / near if near else None
    d["median energy by age"] = {g: float(np.mean([f["energy by age"][g] for f in F if f["energy by age"][g] is not None])) for g in ("20-30", "30-40", "40-50", "50+")}
    return d


def futile(rows, screen="first"):
    """Halfway (first INTERIM seeds per policy): stop if the mean margin for mothers (S3) is not above 0, or a run already died out."""
    v = [margin(r, "mothers", SCREENS[screen]["giver"]) for r in rows if r["end"] == "step limit"]
    return len(v) < len(rows) or None in v or bool(np.mean(v) <= 0)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs-dir", required=True)
    ap.add_argument("--out", type=Path, required=True, help="new folder, or one to resume")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--screen", choices=SCREENS, default="first")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    saved = a.out / "runs.jsonl.gz"
    if (a.out / "verdict.json").exists():
        raise FileExistsError(a.out / "verdict.json")
    old = [json.loads(x) for x in gzip.open(saved, "rt")] if saved.exists() else []
    every, rows, stopped = jobs(a.screen), [], False
    first = [j for j in every if j[1] < interim(a.screen)]
    for batch in (first, [j for j in every if j[1] >= interim(a.screen)]):
        new = [r for r in old if (r["policy"], r["i"]) in batch]
        if any(r.get("screen", "first") != a.screen for r in new):
            raise ValueError(f"{saved} holds runs of another screen")
        if not new:
            new = run_jobs(one, [(a.runs_dir, a.screen, j) for j in batch], a.workers)
            with gzip.open(saved, "at") as f:
                f.writelines(json.dumps(r) + "\n" for r in new)
        rows += new
        print(len(rows), "runs done", flush=True)
        if batch == first and SCREENS[a.screen].get("halfway", True) and futile(new, a.screen):
            print("stopped halfway")
            stopped = True
            break
    v = judge(rows, stopped, a.screen)
    (a.out / "verdict.json").write_text(json.dumps(v, indent=1))
    print(json.dumps(v, indent=1))


if __name__ == "__main__":
    main()
