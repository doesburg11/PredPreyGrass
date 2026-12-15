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
ARMS, NEED = 4, 2000  # resolved trials needed per arm per night
MAX_CENSORED = 0.05
R_NEAR, R_SCATTER = 0.10, 0.03
MAX_TMRCA, FROM = 15000, 10000  # P5: mean TMRCA (steps) at snapshots from this many steps after burn-in


def seed_of(policy, i):
    return FIRST_SEED + 100 * POLICIES.index(policy) + i


def jobs(seeds=range(SEEDS)):
    return [(k, i, s) for i in seeds for k in POLICIES for s in (False, True)]


def one(job):
    from . import m0

    runs, (k, i, s) = job
    return {"i": i, **m0.run(runs, k, seed_of(k, i), s)}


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
    done = [t for r in near for t in r["trials"]]
    resolved = sum(t["end"] in ("lost", "fixed") for t in done)
    seconds = sum(r["seconds"] for r in near)
    per_night = resolved / seconds * NIGHT / ARMS if seconds else 0.0
    out["P2 trials per arm per night"] = {"resolved": resolved, "core seconds": seconds, "projected": per_night, "met": per_night >= NEED}
    cens = sum(t["end"] == "censored" for t in done) / len(done) if done else 1.0
    out["P3 censored share"] = {"share": cens, "trials": len(done), "met": bool(done) and cens <= MAX_CENSORED}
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
    late = [x for r in near if r["end"] == "step limit" for k, x in enumerate(r.get("tmrca", []))
            if (k + 1) * 2500 >= FROM]  # snapshots every 2,500 steps after burn-in
    vals = [x if x is not None else float("inf") for x in late]  # not coalesced counts as longer than any bar
    mt = float(np.mean(vals)) if vals else float("inf")
    out["P5 takeover time"] = {"mean tmrca": mt, "snapshots": len(vals), "not coalesced": sum(x is None for x in late),
                               "median": float(np.median(vals)) if vals else None, "met": bool(vals) and mt <= MAX_TMRCA}
    out["M0 passed"] = (not stopped) and all(v["met"] for k, v in out.items() if k.startswith("P"))
    fx = [t for t in done if t["end"] in ("lost", "fixed")]
    out["described"] = {
        "fixed share": float(np.mean([t["end"] == "fixed" for t in fx])) if fx else None,
        "mean 1/N at start": float(np.mean([1 / t["n0"] for t in fx])) if fx else None,
        "mean trial steps": float(np.mean([t["steps"] for t in fx])) if fx else None,
        "mean steps of fixed trials": float(np.mean([t["steps"] for t in fx if t["end"] == "fixed"])) if any(t["end"] == "fixed" for t in fx) else None,
        "predators": float(np.mean([x["predators"] for r in near for x in r["rows"]])) if near else None,
        "steps per second": float(np.mean([r["world steps"] / r["seconds"] for r in near if r["end"] == "step limit"])) if near else None,
        "scatter runs, resolved trials": sum(t["end"] in ("lost", "fixed") for r in rows if r["scatter"] for t in r["trials"]),
    }
    return out


def futile(rows):
    """Halfway (seeds 0-1): stop if P1 can no longer be met, or the projected throughput is below half the bar."""
    lost = {s: sum(r["end"] != "step limit" for r in rows if r["scatter"] == s) for s in (False, True)}
    if any(SEEDS * len(POLICIES) - v < MIN_ALIVE for v in lost.values()):
        return True
    near = [r for r in rows if not r["scatter"]]
    resolved = sum(t["end"] in ("lost", "fixed") for r in near for t in r["trials"])
    seconds = sum(r["seconds"] for r in near)
    return not seconds or resolved / seconds * NIGHT / ARMS < NEED / 2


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
