"""Registered runs and tests of PREREG_KS03.md: how relatedness affects competition between predators for prey."""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from .predator_runs import flip_p, interval
from .simulation import run_jobs

POLICIES, SCALE, SEEDS, FIRST_SEED = (43, 44, 45, 46, 47), 8, 5, 3000
ARMS = {"local": {}, "scatter": {"scatter": True}}  # newborn predators next to the mother, or on a random free cell
SETTINGS = {"sigma": 0.03, "burn": 1000, "forks": 20, "steps": 100, "copies": 3, "spacing": 45}
NEAR, FAR = (1, 5), (16, 20)  # rings (Chebyshev distance to the focal), both ends included
DEPTH = 1  # kin: same ancestor 500 steps before the fork (competition.DEPTHS[1])
ALPHA, MIN_POLICIES, MIN_PAIRS = 0.05, 4, 20
INTERIM = 3  # seeds per policy in the first batch


def seed_of(policy, i):
    return FIRST_SEED + 100 * POLICIES.index(policy) + i


def jobs():
    return [(k, i, arm) for i in range(SEEDS) for k in POLICIES for arm in ARMS]


def one(job):
    from . import competition as c

    runs, (k, i, arm) = job
    out = c.run(runs, k, seed_of(k, i), scale=SCALE, **SETTINGS, **ARMS[arm])
    forks = [{"step": x["step"], "focals": x["focals"], "shared": x["shared"], "predators": x["predators"], "prey": x["prey"],
              "count": x["count"].sum(0).tolist(), "delta": x["delta"].sum(0).tolist(), "eaten": x["eaten"].sum(1).tolist(),
              "focal_eaten": float(x["focal_eaten"].sum()), "focal_children": int(x["focal_children"].sum())} for x in out["forks"]]
    return {"policy": k, "i": i, "arm": arm, "seed": seed_of(k, i), "end": out["end"], "forks": forks}


def ring(a, lo, hi):
    return a[lo : hi + 1].sum(0)


def parts(run, what="eaten", depth=DEPTH, near=NEAR, window=-1):
    """Sums over a run's forks. Returns (gain to kin in excess of chance, gain, near recipients, background per recipient,
    focals). Gains are corrected by the background: the gain per recipient in the far ring."""
    F = run["forks"]
    cnt = [np.array(f["count"])[:, depth] for f in F]  # distance x kin
    g = [np.array(f["eaten"])[window][:, depth] if what == "eaten" else np.array(f["delta"])[:, depth].astype(float) for f in F]
    far_n = sum(ring(c, *FAR).sum() for c in cnt)
    bg = sum(ring(x, *FAR).sum() for x in g) / far_n if far_n else 0.0
    excess = gain = n = 0.0
    for f, c, x in zip(F, cnt, g, strict=True):
        P = f["shared"][depth]
        cn, xn = ring(c, *near), ring(x, *near)
        kin, all_ = xn[1] - bg * cn[1], xn.sum() - bg * cn.sum()
        excess += (kin - P * all_) / (1 - P)
        gain += all_
        n += cn.sum()
    return excess, gain, n, bg, sum(f["focals"] for f in F)


def local(run):
    """H3a: extra prey energy eaten per recipient within the near ring, minus the same in the far ring."""
    _, gain, n, _, _ = parts(run)
    return gain / n if n else None


def kin_excess(run):
    """H3b: per focal, extra prey energy eaten by the focal's kin in the near ring, beyond what chance would give them."""
    excess, _, _, _, focals = parts(run)
    return excess / focals if focals else None


def headcount(run, depth=DEPTH, d=(1, 1)):
    """Relatedness of the recipients at these distances to the focal, from counts (as KS-02)."""
    num = n = 0.0
    for f in run["forks"]:
        P, c = f["shared"][depth], ring(np.array(f["count"])[:, depth], *d)
        num += (c[1] - P * c.sum()) / (1 - P)
        n += c.sum()
    return num / n if n else None


def pooled_ratio(runs, **kw):
    """Competition-weighted relatedness: kin excess over gain, pooled over runs, with a bootstrap interval over runs. Only estimable
    if the gain itself is shown: above 0 in every bootstrap resample; otherwise None."""
    p = np.array([parts(r, **kw)[:2] for r in runs])
    b = p[np.random.default_rng(2).integers(0, len(p), (10_000, len(p)))].sum(1)
    if (b[:, 1] <= 0).any():
        return None
    q = b[:, 0] / b[:, 1]
    return [float(p[:, 0].sum() / p[:, 1].sum()), float(np.quantile(q, 0.025)), float(np.quantile(q, 0.975))]


def test(a, b, sign, min_pairs=MIN_PAIRS):
    """a, b: {(policy, i): value or None}; complete pairs only. Invalid with fewer than min_pairs pairs."""
    q = sorted(k for k in a if a[k] is not None and b.get(k) is not None)
    if len(q) < min_pairs:
        return {"valid": False, "pairs": len(q)}
    d = {k: a[k] - b[k] for k in q}
    by = {k: float(np.mean([v for s, v in d.items() if s[0] == k])) for k in POLICIES if any(s[0] == k for s in d)}
    v = list(d.values())
    return {"valid": True, "pairs": len(q), "treated": float(np.mean([a[k] for k in q])), "control": float(np.mean([b[k] for k in q])),
            "difference": float(np.mean(v)), "interval": interval(v), "p": flip_p(v), "by_policy": by,
            "policies": sum(sign * x > 0 for x in by.values()), "right_way": bool(sign * np.mean(v) > 0)}


def judge(rows, stopped=False):
    cell = {a: {(r["policy"], r["i"]): r for r in rows if r["arm"] == a} for a in ARMS}
    want = {(k, i) for k in POLICIES for i in range(INTERIM if stopped else SEEDS)}
    if any(set(c) != want for c in cell.values()) or len(rows) != 2 * len(want):
        raise ValueError("not the registered design")
    pairs = {q for q in want if all(cell[a][q]["end"] == "step limit" for a in ARMS)}  # a run that dies out drops its pair
    ok = {a: {q: r for q, r in c.items() if q in pairs} for a, c in cell.items()}
    val = lambda f, a: {q: (f(r) if q in pairs else None) for q, r in cell[a].items()}  # noqa: E731
    least = MIN_PAIRS * INTERIM // SEEDS if stopped else MIN_PAIRS
    out = {"H3a": test(val(local, "local"), dict.fromkeys(cell["local"], 0.0), 1, least),
           "H3b": test(val(kin_excess, "local"), val(kin_excess, "scatter"), 1, least)}
    if stopped:
        for t in out.values():
            t.update(p=1.0, stopped_halfway=True)
    order, still, m = sorted(out, key=lambda k: out[k].get("p", 1.0)), True, len(out)
    for rank, name in enumerate(order):
        t = out[name]
        t["p_holm"] = min(1.0, max([out[q]["p_holm"] for q in order[:rank]] + [t.get("p", 1.0) * (m - rank)]))
        still = still and t["p_holm"] < ALPHA
        t["verdict"] = ("not met" if stopped else "invalid" if not t["valid"]
                        else "met" if still and t["right_way"] and t["policies"] >= MIN_POLICIES else "not met")
    out["extinct"] = sum(r["end"] == "extinct" for r in rows)
    out["described"] = describe(ok)
    return out


def describe(ok):
    """Registered descriptions (no pass bar): competition-weighted relatedness against the relatedness of next-door neighbours."""
    from .competition import DEPTHS

    out = {}
    for a, c in ok.items():
        runs = list(c.values())
        if not runs:
            continue
        d = {}
        for q, name in enumerate([*map(str, DEPTHS), "founder"]):
            r1 = [headcount(r, q) for r in runs]
            rc = {f"r_c d1-{hi}": pooled_ratio(runs, depth=q, near=(1, hi)) for hi in (5, 10, 15)}
            p = np.array([parts(r, depth=q)[:2] for r in runs])
            h = np.array([[headcount(r, q), 0] for r in runs])[:, 0]
            boot = np.random.default_rng(3).integers(0, len(runs), (10_000, len(runs)))
            g = p[boot, 1].sum(1)
            diff = h[boot].mean(1) - p[boot, 0].sum(1) / np.where(g > 0, g, np.nan)
            d[name] = {"r next door (d=1)": float(np.mean(r1)), "r d1-5 (counts)": float(np.mean([headcount(r, q, (1, 5)) for r in runs])), **rc,
                       "r next door minus r_c d1-5": None if rc["r_c d1-5"] is None or np.isnan(diff).any() else
                       [float(np.mean(r1)) - rc["r_c d1-5"][0], float(np.quantile(diff, 0.025)), float(np.quantile(diff, 0.975))],
                       "r_c d1-5, half window": pooled_ratio(runs, depth=q, window=0), "r_c d1-5, children": pooled_ratio(runs, depth=q, what="delta")}
        kernel = {}
        for lo, hi in ((1, 1), (2, 3), (4, 5), (6, 10), (11, 15)):
            v = []
            for r in runs:
                _, gain, n, _, _ = parts(r, near=(lo, hi))
                v.append(gain / n if n else np.nan)
            kernel[f"d{lo}-{hi}"] = [float(np.nanmean(v)), *interval([x for x in v if x == x])]
        same_place = {}
        for lab, k in (("kin", 1), ("non-kin", 0)):
            g = n = 0.0
            for r in runs:
                _, _, _, bg, _ = parts(r)
                for f in r["forks"]:
                    cn = ring(np.array(f["count"])[:, DEPTH], *NEAR)[k]
                    g += ring(np.array(f["eaten"])[-1][:, DEPTH], *NEAR)[k] - bg * cn
                    n += cn
            same_place[lab] = float(g / n) if n else None
        F = [f for r in runs for f in r["forks"]]
        out[a] = {"runs": len(runs), "focals": sum(f["focals"] for f in F), "predators": float(np.mean([f["predators"] for f in F])),
                  "prey": float(np.mean([f["prey"] for f in F])), "focal prey energy eaten": sum(f["focal_eaten"] for f in F) / sum(f["focals"] for f in F),
                  "focal children": sum(f["focal_children"] for f in F) / sum(f["focals"] for f in F),
                  "background per recipient": float(np.mean([parts(r)[3] for r in runs])),
                  "gain per recipient by distance, minus background": kernel, "gain per recipient d1-5, kin vs non-kin": same_place, "by depth": d}
    return out


def futile(rows):
    """Halfway (3 of 5 seeds per policy): stop if local competition does not show (H3a's mean over complete pairs is not above 0)."""
    done = {}
    for r in rows:
        done.setdefault((r["policy"], r["i"]), []).append(r)
    v = [local(r) for pair in done.values() if all(x["end"] == "step limit" for x in pair) for r in pair if r["arm"] == "local"]
    return not v or bool(np.mean(v) <= 0)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs-dir", required=True)
    ap.add_argument("--out", type=Path, required=True, help="new folder, or one to resume")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    saved = a.out / "runs.jsonl.gz"
    if (a.out / "verdict.json").exists():
        raise FileExistsError(a.out / "verdict.json")
    old = [json.loads(x) for x in gzip.open(saved, "rt")] if saved.exists() else []
    every, rows, stopped = jobs(), [], False
    first = [j for j in every if j[1] < INTERIM]
    for batch in (first, [j for j in every if j[1] >= INTERIM]):
        new = [r for r in old if (r["policy"], r["i"], r["arm"]) in batch]
        if not new:  # a batch is saved as a whole
            new = run_jobs(one, [(a.runs_dir, j) for j in batch], a.workers)
            with gzip.open(saved, "at") as f:
                f.writelines(json.dumps(r) + "\n" for r in new)
        rows += new
        print(len(rows), "runs done", flush=True)
        if batch == first and futile(new):
            print("stopped halfway: no local competition shown")
            stopped = True
            break
    v = judge(rows, stopped)
    (a.out / "verdict.json").write_text(json.dumps(v, indent=1))
    print(json.dumps(v, indent=1))


if __name__ == "__main__":
    main()
