"""Registered runs and checks of the hungry-infant screen (PREREG_HUNGRY.md): as hi_runs.py, gifts only to infants below HUNGRY energy,
FORKS forks per world, new seeds."""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from ..eco_evolutionary_kin_selection.simulation import run_jobs

POLICIES, SEEDS, FIRST_SEED = (43, 44, 45, 46, 47), 8, 40000
HUNGRY, FORKS = 2.5, 15  # infant energy below 2.5: about 16 steps from starving if unfed
MIN_DONE = 36  # of 40 worlds
MIN_TREATED = 200  # treated infants and treated adults, each
BAR, BARE = 8.8, 3.3  # b/c with the competition correction (r 0.30, r_c 0.21 assumed); bare 1 / r
BOOT = 10_000


def seed_of(policy, i):
    return FIRST_SEED + 100 * POLICIES.index(policy) + i


def jobs(seeds=range(SEEDS)):
    return [(k, i) for i in seeds for k in POLICIES]


def one(job):
    from . import infant_value

    runs, (k, i) = job
    return {"i": i, **infant_value.run(runs, k, seed_of(k, i), forks=FORKS, hungry=HUNGRY)}


def sums(run, mark):
    """Per world: (sum of gains, treated infants, sum of losses, treated adults) at this mark."""
    g = [v for x in run["forks"] for v in x["marks"][str(mark)]["gain"]]
    l = [v for x in run["forks"] for v in x["marks"][str(mark)]["loss"]]
    return np.array([sum(g), len(g), sum(l), len(l)], float)


def ratio(b, c):
    """b / c; with c <= 0 the ratio is undefined and counts as failing a lower bar (-inf)."""
    return b / c if c > 0 else -np.inf


def estimate(runs, mark=750, boot=BOOT):
    """Pooled b (per treated infant) and c (per treated adult) and b/c, with intervals from resampling worlds."""
    s = np.array([sums(r, mark) for r in runs])
    if not len(s) or s[:, 1].sum() == 0 or s[:, 3].sum() == 0:
        return None
    tot = s.sum(0)
    b, c = tot[0] / tot[1], tot[2] / tot[3]
    idx = np.random.default_rng(2).integers(0, len(s), (boot, len(s)))
    t = s[idx].sum(1)
    ok = (t[:, 1] > 0) & (t[:, 3] > 0)
    bb, cc = t[ok, 0] / t[ok, 1], t[ok, 2] / t[ok, 3]
    rr = np.array([ratio(x, y) for x, y in zip(bb, cc)])
    q = lambda v: [float(np.quantile(v, 0.025, method="lower")), float(np.quantile(v, 0.975, method="higher"))]
    return {"b": float(b), "b interval": q(bb), "c": float(c), "c interval": q(cc), "b/c": float(ratio(b, c)), "b/c interval": q(rr),
            "share of resamples with c <= 0": float(np.mean(cc <= 0)),
            "treated infants": int(tot[1]), "treated adults": int(tot[3]), "worlds": len(s)}


def judge(rows, stopped=False):
    seeds = range(SEEDS // 2 if stopped else SEEDS)
    if sorted((r["policy"], r["i"]) for r in rows) != sorted(jobs(seeds)) or any(r["seed"] != seed_of(r["policy"], r["i"]) for r in rows):
        raise ValueError("not the registered design")
    done = [r for r in rows if r["end"] == "done"]
    e = estimate(rows)  # every finished fork, also from worlds that died out later
    lost = [r["lost fork"]["extinct"] for r in rows if r["end"] == "extinct" and "lost fork" in r]
    out = {"worlds done": len(done), "of": len(rows), "estimate at 750": e,
           "forks lost to extinction, by copies that died": [", ".join(x) for x in lost]}
    by_treatment = sum("original" not in x for x in lost)  # a gift or loss copy died while the original lived: treatment-dependent censoring
    out["forks lost where only a treated copy died"] = by_treatment
    enough = (not stopped) and by_treatment == 0 and len(done) >= MIN_DONE and e is not None and min(e["treated infants"], e["treated adults"]) >= MIN_TREATED
    out["N1 the cost is real (c > 0)"] = {"met": bool(enough and e["c interval"][0] > 0)}
    out["N2 b/c at least the corrected bar"] = {"bar": BAR, "met": bool(enough and e["b/c"] >= BAR)}
    out["N3 b/c clearly above the bare bar"] = {"bar": BARE, "met": bool(enough and e["b/c interval"][0] >= BARE)}
    out["enough data"] = bool(enough)
    out["screen passed"] = all(v["met"] for k, v in out.items() if k[:1] == "N")
    forks = [x for r in rows for x in r["forks"]]
    pairs = np.array([x["pairs (not mother-child), own descendant, same ancestor"] for x in forks]).sum(0) if forks else None
    out["described"] = {
        "estimate at 200": estimate(rows, 200),
        "others per gift, gift copy (750)": float(np.sum([x["marks"]["750"]["others, gift copy"] for x in forks]) / max(1, e["treated infants"])) if e else None,
        "others per loss, cost copy (750)": float(np.sum([x["marks"]["750"]["others, cost copy"] for x in forks]) / max(1, e["treated adults"])) if e else None,
        "adult-infant pairs in view (not mother-child), share own descendant, share same ancestor 500 steps back":
            [int(pairs[0]), float(pairs[1] / pairs[0]), float(pairs[2] / pairs[0])] if pairs is not None and pairs[0] else None,
        "infant energy at the gift (median)": float(np.median([v for x in forks for v in x["infant energy"]])) if forks else None,
        "treated infants with a living mother (share)": float(sum(x["treated infants with a living mother"] for x in forks) / max(1, sum(x["k"] for x in forks))) if forks else None,
        "infants that died before weaning (share, original copies, whole runs)": (lambda d: float(d[0] / max(1, d[0] + d[1])))(
            np.sum([r["infants died, weaned (original copy, whole run)"] for r in rows if "infants died, weaned (original copy, whole run)" in r], 0))
        if any("infants died, weaned (original copy, whole run)" in r for r in rows) else None,
        "adult energy at the loss (median)": float(np.median([v for x in forks for v in x["adult energy"]])) if forks else None,
        "k per fork (mean)": float(np.mean([x["k"] for x in forks])) if forks else None,
        "predators (mean)": float(np.mean([x["predators"] for x in forks])) if forks else None,
        "seconds per world (mean)": float(np.mean([r["seconds"] for r in rows])),
    }
    return out


def futile(rows):
    """Halfway (seeds 0-3): stop if too many worlds died, if c lies wholly below 0, or if b/c (with c > 0) is below the bare bar."""
    lost = sum(r["end"] != "done" for r in rows)
    if SEEDS * len(POLICIES) - lost < MIN_DONE:
        return True
    e = estimate(rows)
    if e is None:
        return True
    return e["c interval"][1] < 0 or (e["c"] > 0 and e["b/c"] < BARE)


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
