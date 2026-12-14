"""Registered runs and tests of PREREG_PREDATORS.md: KS-01a, KS-01b and KS-02 with predators that inherit."""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from .simulation import run_jobs

POLICIES, SCALE = (43, 44, 45, 46, 47), 8
SEEDS, STEPS = 8, 2000  # per policy; short runs
LONG_SEEDS, LONG_STEPS, SIGMA, CONTEST = 4, 10_000, 0.03, 1000
FIRST_SEED = 1000
ARMS = {"control": {}, "save2": {"loss_factor": 0.02}, "save10": {"loss_factor": 0.10}, "scatter": {"scatter": True}}
ALPHA, MIN_POLICIES = 0.05, 4
TESTS = {"KS-01a, 10% saving": ("save10", "allele", 1), "KS-01a, 2% saving": ("save2", "allele", 1), "KS-02": ("scatter", "relatedness", -1)}


def seed_of(policy, i):
    """Every policy has its own seeds; the arms of a pair share one."""
    return FIRST_SEED + 100 * POLICIES.index(policy) + i


def jobs(which):
    if which == "short":
        return [(which, k, i, arm) for k in POLICIES for i in range(SEEDS) for arm in ARMS]
    return [(which, k, i, arm) for i in range(LONG_SEEDS) for k in POLICIES for arm in ("evolving", "drifting")]


def one(job):
    from . import predators as p

    runs, (which, k, i, arm) = job
    if which == "short":
        out = p.run(runs, k, seed_of(k, i), STEPS, SCALE, **ARMS[arm])
    else:
        out = p.run(runs, k, seed_of(k, i) + 50, LONG_STEPS, SCALE, every=250, founders=p.same, sigma=SIGMA, act_as_ancestor=arm == "drifting",
                    keep_genomes=True)
        genomes = out.pop("genomes")
        out["contest"] = None
        if out["end"] != "extinct":
            c = p.run(runs, k, seed_of(k, i) + 70, CONTEST, SCALE, founders=p.against_ancestor(genomes))
            out["contest"] = {"end": c["end"], "rows": c["rows"]}
    return dict(kind=which, i=i, arm=arm, **out)


def flip_p(d, n=200_000):
    """Two-sided paired sign-flip test on the mean, n random flips."""
    d, r, hits = np.asarray(d, float), np.random.default_rng(0), 0
    for _ in range(n // 10_000):
        hits += int((np.abs((r.integers(0, 2, (10_000, len(d))) * 2 - 1) @ d) >= abs(d.sum()) - 1e-9).sum())
    return (hits + 1) / (n + 1)


def interval(d):
    d = np.asarray(d, float)
    m = d[np.random.default_rng(1).integers(0, len(d), (10_000, len(d)))].mean(1)
    return [float(np.quantile(m, 0.025)), float(np.quantile(m, 0.975))]


def test(a, b, sign):
    """a, b: {(policy, i): value or None}. Any missing value makes the test invalid."""
    if set(a) != set(b) or None in [*a.values(), *b.values()]:
        return {"valid": False}
    d = {q: a[q] - b[q] for q in sorted(a)}
    by = {k: float(np.mean([v for q, v in d.items() if q[0] == k])) for k in POLICIES}
    v = list(d.values())
    return {"valid": True, "treated": float(np.mean(list(a.values()))), "control": float(np.mean(list(b.values()))), "difference": float(np.mean(v)),
            "interval": interval(v), "p": flip_p(v), "by_policy": by, "policies": sum(sign * x > 0 for x in by.values()),
            "right_way": bool(sign * np.mean(v) > 0)}


def final(run, steps, measure):
    """The measure at the registered last step, or None if the run did not get there with both species alive."""
    x = run["rows"][-1] if run else None
    return x[measure] if x and run["end"] == "step limit" and x["step"] == steps and x["predators"] and x["prey"] else None


def contest_share(r):
    return None if final(r, LONG_STEPS, "predators") is None else final(r["contest"], CONTEST, "allele")


def judge(rows, stopped=False):
    """stopped: KS-01b ended halfway by the stop rule; it is then "not met", and keeps its place in Holm's correction with p = 1."""
    long_seeds = LONG_SEEDS // 2 if stopped else LONG_SEEDS
    cell = {}
    for r in rows:
        cell.setdefault((r["kind"], r["arm"]), {})[r["policy"], r["i"]] = r
    want = {(w, a): {(k, i) for k in POLICIES for i in range(SEEDS if w == "short" else long_seeds)}
            for w, arms in (("short", ARMS), ("long", ("evolving", "drifting"))) for a in arms}
    if {q: set(v) for q, v in cell.items()} != want or len(rows) != sum(map(len, want.values())):
        raise ValueError("not the registered design")
    last = lambda arm, m: {q: final(r, STEPS, m) for q, r in cell["short", arm].items()}  # noqa: E731
    out = {name: test(last(arm, m), last("control", m), sign) for name, (arm, m, sign) in TESTS.items()}
    share = {a: {q: contest_share(r) for q, r in cell["long", a].items()} for a in ("evolving", "drifting")}
    out["KS-01b"] = test(share["evolving"], share["drifting"], 1)
    if stopped:
        out["KS-01b"].update(p=1.0, stopped_halfway=True)
    # Holm over the four tests; an invalid one keeps its place with p = 1
    order, still, m = sorted(out, key=lambda k: out[k].get("p", 1.0)), True, len(out)
    for rank, name in enumerate(order):
        t = out[name]
        t["p_holm"] = min(1.0, max([out[q]["p_holm"] for q in order[:rank]] + [t.get("p", 1.0) * (m - rank)]))
        still = still and t["p_holm"] < ALPHA
        t["verdict"] = "invalid" if not t["valid"] else "met" if still and t["right_way"] and t["policies"] >= MIN_POLICIES else "not met"
    out["extinct"] = sum(r["end"] == "extinct" for r in rows)
    v = [x for x in share["evolving"].values() if x is not None]
    out["described"] = {"evolved share against the ancestor": [float(np.mean(v)), *interval(v)] if v else None,
                        "by arm": {f"{w} {a}": {m: float(np.mean([r["rows"][-1][m] for r in c.values() if r["rows"][-1][m] is not None] or [np.nan]))
                                                for m in ("predators", "prey", "allele", "lineages", "relatedness")} for (w, a), c in cell.items()}}
    return out


def futile(rows):
    """Halfway (two seeds per policy): stop KS-01b if evolving networks do not do better than drifting ones on average, or if a
    run or contest already failed, which makes the test invalid whatever follows."""
    g = {a: [contest_share(r) for r in rows if r["arm"] == a] for a in ("evolving", "drifting")}
    return None in g["evolving"] + g["drifting"] or bool(np.mean(g["evolving"]) <= np.mean(g["drifting"]))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs-dir", required=True)
    ap.add_argument("--out", type=Path, required=True, help="new folder, or one to resume")
    ap.add_argument("--workers", type=int, default=3)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    saved = a.out / "runs.jsonl.gz"
    if (a.out / "verdict.json").exists():
        raise FileExistsError(a.out / "verdict.json")
    old = [json.loads(x) for x in gzip.open(saved, "rt")] if saved.exists() else []
    long, rows, stopped = jobs("long"), [], False
    half = len(long) // 2
    for batch in (jobs("short"), long[:half], long[half:]):
        new = [r for r in old if (r["kind"], r["policy"], r["i"], r["arm"]) in batch]
        if not new:  # a batch is saved as a whole
            new = run_jobs(one, [(a.runs_dir, j) for j in batch], a.workers)
            with gzip.open(saved, "at") as f:
                f.writelines(json.dumps(r) + "\n" for r in new)
        rows += new
        print(len(rows), "runs done", flush=True)
        if batch == long[:half] and futile(new):
            print("KS-01b stopped halfway")
            stopped = True
            break
    v = judge(rows, stopped)
    (a.out / "verdict.json").write_text(json.dumps(v, indent=1))
    print(json.dumps(v, indent=1))


if __name__ == "__main__":
    main()
