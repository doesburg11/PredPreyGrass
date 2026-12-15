"""Registered runs and checks of M0 (PREREG_M0.md)."""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from ..eco_evolutionary_kin_selection.predator_runs import interval
from ..eco_evolutionary_kin_selection.simulation import run_jobs

POLICIES, SEEDS, FIRST_SEED = (43, 44, 45, 46, 47), 4, 10000
MIN_ALIVE = 18  # of 20 runs per placement
NIGHT = 28 * 10 * 3600  # core-seconds in one night: 28 single-thread workers, 10 hours
ARMS, DIFF = 4, 0.20  # arms sharing one night; relative difference in mean growth the later tests must detect
R_NEAR, R_SCATTER = 0.10, 0.03


def seed_of(policy, i):
    return FIRST_SEED + 100 * POLICIES.index(policy) + i


def jobs(seeds=range(SEEDS)):
    return [(k, i, s) for i in seeds for k in POLICIES for s in (False, True)]


def one(job):
    from . import m0

    runs, (k, i, s) = job
    return {"i": i, **m0.run(runs, k, seed_of(k, i), s)}


def growth_values(runs, mark=750):
    """Per finished neutral marker: carriers' share of predators at `mark` steps, relative to 1 / N at its start (1 = kept its share)."""
    out = []
    for r in runs:
        if r["end"] != "step limit":
            continue
        for g in r.get("growth", []):
            m = g["marks"].get(str(mark))
            if m and m["predators"]:
                out.append(m["carriers"] / m["predators"] * g["n0"])
    return out


def power(runs):
    """With the world as the unit (markers in one world are not independent): worlds needed per arm to detect a DIFF relative difference
    in mean growth (two-sided 5%, 80% power, two equal arms), from the spread of per-world means; and the worlds per arm one night gives at
    the measured core-seconds per world (all arms run alike, with as many markers per world)."""
    done = [r for r in runs if r["end"] == "step limit"]
    means = [float(np.mean(v)) for r in done for v in [growth_values([r])] if v]
    seconds = sum(r["seconds"] for r in runs)  # time of every attempted world, extinct ones included
    y = growth_values(done)
    if len(means) < 5 or len(y) < 30 or not seconds or np.mean(means) <= 0:
        return {"worlds": len(means), "markers": len(y), "needed": None, "projected": 0.0, "met": False}
    m, sd = float(np.mean(means)), float(np.std(means, ddof=1))
    needed = 2 * (1.96 + 0.8416) ** 2 * sd ** 2 / (DIFF * m) ** 2
    projected = len(means) / seconds * NIGHT / ARMS
    return {"worlds": len(means), "markers": len(y), "mean": m, "sd of world means": sd, "needed worlds": needed,
            "needed": needed, "projected": projected, "met": projected >= needed}


def mean_r(run):
    v = [x for x in run["relatedness"] if x is not None]
    return float(np.mean(v)) if v else None


def judge(rows, stopped=False):
    seeds = range(SEEDS // 2 if stopped else SEEDS)
    if sorted((r["policy"], r["i"], r["scatter"]) for r in rows) != sorted(jobs(seeds)) or \
            any(r["seed"] != seed_of(r["policy"], r["i"]) for r in rows):
        raise ValueError("not the registered design")
    per = len(seeds) * len(POLICIES)
    need_alive = MIN_ALIVE * per // (SEEDS * len(POLICIES))
    out = {}
    alive = {s: sum(r["end"] == "step limit" for r in rows if r["scatter"] == s) for s in (False, True)}
    out["P1 predators persist"] = {"near mother": alive[False], "scatter": alive[True], "of": per,
                                   "met": alive[False] >= need_alive and alive[True] >= need_alive}
    near = [r for r in rows if not r["scatter"]]
    y = growth_values(near)
    out["P2 growth test has power"] = power(near)
    cell = {(r["policy"], r["i"], r["scatter"]): mean_r(r) for r in rows if r["end"] == "step limit"}
    pairs = [cell[(k, i, False)] - cell[(k, i, True)] for (k, i, s) in cell if not s and (k, i, True) in cell
             and None not in (cell[(k, i, False)], cell[(k, i, True)])]
    rn = [v for (k, i, s), v in cell.items() if not s and v is not None]
    rs = [v for (k, i, s), v in cell.items() if s and v is not None]
    ok = bool(pairs) and len(pairs) >= need_alive
    p4 = {"near mother": float(np.mean(rn)) if rn else None, "scatter": float(np.mean(rs)) if rs else None,
          "difference": float(np.mean(pairs)) if pairs else None, "interval": interval(pairs) if pairs else None, "pairs": len(pairs)}
    p4["met"] = ok and p4["near mother"] >= R_NEAR and p4["scatter"] <= R_SCATTER and p4["interval"][0] > 0
    out["P4 neighbours related by place"] = p4
    out["M0 passed"] = (not stopped) and all(v["met"] for k, v in out.items() if k.startswith("P"))
    done = [t for r in near for t in r["trials"]]
    fx = [t for t in done if t["end"] in ("lost", "fixed")]
    late = [x for r in near if r["end"] == "step limit" for k, x in enumerate(r.get("tmrca", [])) if (k + 1) * 2500 >= 10000]
    out["described"] = {
        "fixed share": float(np.mean([t["end"] == "fixed" for t in fx])) if fx else None,
        "mean 1/N at start": float(np.mean([1 / t["n0"] for t in fx])) if fx else None,
        "mean trial steps": float(np.mean([t["steps"] for t in fx])) if fx else None,
        "mean steps of fixed trials": float(np.mean([t["steps"] for t in fx if t["end"] == "fixed"])) if any(t["end"] == "fixed" for t in fx) else None,
        "predators": float(np.mean([x["predators"] for r in near for x in r["rows"]])) if near else None,
        "steps per second": float(np.mean([r["world steps"] / r["seconds"] for r in near if r["end"] == "step limit"])) if near else None,
        "full-takeover trials resolved, censored": [len(fx), sum(t["end"] == "censored" for t in done)],
        "tmrca from 10,000 steps (not coalesced)": [float(np.mean([x for x in late if x is not None])) if any(x is not None for x in late) else None,
                                                     sum(x is None for x in late)],
        "growth, mean ratio at 150 / 300 / 750": [float(np.mean(growth_values(near, m))) if growth_values(near, m) else None for m in (150, 300, 750)],
        "growth, share of markers with no carriers at 750": float(np.mean([v == 0 for v in y])) if y else None,
        "growth markers, scatter runs": len(growth_values([r for r in rows if r["scatter"]])),
    }
    return out


def futile(rows):
    """Halfway (seeds 0-1): stop if P1 can no longer be met, or projected growth trials per arm are below half of those needed."""
    lost = {s: sum(r["end"] != "step limit" for r in rows if r["scatter"] == s) for s in (False, True)}
    if any(SEEDS * len(POLICIES) - v < MIN_ALIVE for v in lost.values()):
        return True
    near = [r for r in rows if not r["scatter"]]
    p = power(near)
    return p["needed"] is None or p["projected"] < p["needed"] / 2


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs-dir", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=20)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    saved = a.out / "runs.jsonl.gz"
    if (a.out / "verdict.json").exists():
        raise FileExistsError(a.out / "verdict.json")
    old = [json.loads(x) for x in gzip.open(saved, "rt")] if saved.exists() else []
    rows, stopped = [], False
    for batch in (jobs(range(SEEDS // 2)), jobs(range(SEEDS // 2, SEEDS))):
        new = [r for r in old if (r["policy"], r["i"], r["scatter"]) in set(batch)]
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
