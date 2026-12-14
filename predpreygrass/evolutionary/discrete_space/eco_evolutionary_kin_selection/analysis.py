"""Registered analysis of KS-01 and KS-02 (PREREG.md). The run (seed) is the unit; time steps are never pooled."""
import argparse
import gzip
import json
from math import comb

import numpy as np

READOUTS = ("episode_end", "final_step")
PRIMARY = {"KS-01": "allele_frequency", "KS-02": "local_relatedness"}
PREDICTED_SIGN = {"KS-01": 1, "KS-02": -1}
MIN_PAIRS = 15


def sign_flip_p(d):
    """Two-sided paired sign-flip test, all 2^n flips enumerated. Assumes differences symmetric about 0 under the null."""
    d = np.asarray(d, float)
    if len(d) == 0:
        return None
    sums = np.zeros(1)
    for x in d:
        sums = np.concatenate([sums + x, sums - x])
    return float(np.mean(np.abs(sums) >= abs(d.sum()) - 1e-9))


def sign_test_p(d):
    """Two-sided binomial test on the signs (zeros dropped); needs no symmetry."""
    up, down = sum(x > 0 for x in d), sum(x < 0 for x in d)
    n = up + down
    return min(1.0, 2 * sum(comb(n, k) for k in range(min(up, down) + 1)) / 2**n) if n else None


def bootstrap_ci(d, n=20000, seed=0):
    d = np.asarray(d, float)
    if len(d) < 2:
        return None
    means = d[np.random.default_rng(seed).integers(len(d), size=(n, len(d)))].mean(axis=1)
    return [float(x) for x in np.percentile(means, [2.5, 97.5])]


def holm(ps):
    """Holm over the registered family: an unavailable p still counts as one test (as if it were 1)."""
    order = sorted((p, i) for i, p in enumerate(ps) if p is not None)
    out, running = [None] * len(ps), 0.0
    for rank, (p, i) in enumerate(order):
        running = max(running, min(1.0, (len(ps) - rank) * p))
        out[i] = running
    return out


def summary(run, t):
    """Measures of one run at step t; None where undefined (no prey, no local pairs, one lineage left, ...)."""
    if t >= len(run["rows"]):  # prey died out before t
        return None
    row = run["rows"][t]
    born = [v for v in run["lives"] if v["birth"] <= t]
    steps, founder_sizes, founder_kids = [0, 0], [0, 0], [0, 0]
    founders = {v["id"]: v["allele"] for v in born if v["parent"] is None}
    for v in born:
        steps[v["allele"]] += (t if v["death"] is None else min(v["death"], t)) - v["birth"]
        if v["parent"] is None:
            founder_sizes[v["allele"]] += 1
        elif v["parent"] in founders:
            founder_kids[founders[v["parent"]]] += 1
    rate = [100 * b / s if s else None for b, s in zip(row["births_by_allele"], steps)]
    death = [100 * (a + b) / s if s else None
             for a, b, s in zip(row["starved_by_allele"], row["caught_by_allele"], steps)]
    kids = [k / n if n else None for k, n in zip(founder_kids, founder_sizes)]

    def gap(x):
        return x[1] - x[0] if None not in x else None

    keys = ("prey", "predators", "births", "lineages", "local_pairs", "local_identity", "global_identity",
            "excess_identity", "local_relatedness", "allele_frequency")
    return dict({k: row[k] for k in keys}, step=t,
                starved=sum(row["starved_by_allele"]), caught=sum(row["caught_by_allele"]),
                births_per_100_allele0=rate[0], births_per_100_allele1=rate[1], births_per_100_gap=gap(rate),
                deaths_per_100_allele0=death[0], deaths_per_100_allele1=death[1], deaths_per_100_gap=gap(death),
                founder_offspring_allele0=kids[0], founder_offspring_allele1=kids[1], founder_offspring_gap=gap(kids))


def describe(values):
    x = [v for v in values if v is not None]
    return dict(n=len(x), mean=float(np.mean(x)) if x else None, ci=bootstrap_ci(x))


def analyse(runs, steps):
    experiment = runs[0]["experiment"]
    assert all(r["experiment"] == experiment for r in runs)
    by = {(r["seed"], r["treatment"]): r for r in runs}
    seeds = sorted({s for s, _ in by})
    assert len(by) == len(runs) == 2 * len(seeds), "every seed needs exactly one control and one treatment run"
    out = dict(experiment=experiment, seeds=seeds, extinction={}, readouts={}, primary={})
    for arm in (False, True):
        mine = [by[s, arm] for s in seeds]
        reasons = [r["end_reason"] for r in mine]
        out["extinction"]["treatment" if arm else "control"] = dict(
            end_reasons={k: reasons.count(k) for k in sorted(set(reasons))},
            episode_end=sorted(r["episode_end"] for r in mine),
            prey_extinct_by_final_step=sum(r["rows"][-1]["prey"] == 0 for r in mine),
            prey_ids_exhausted=sum(r["prey_ids_exhausted"] for r in mine))
    ends = [by[s, True]["episode_end"] - by[s, False]["episode_end"] for s in seeds]
    out["extinction"]["episode_end_difference"] = describe(ends)
    exhausted = any(r["prey_ids_exhausted"] for r in runs)
    for readout in READOUTS:
        at = {k: summary(r, r["episode_end"] if readout == "episode_end" else steps) for k, r in by.items()}
        table = {}
        for m in summary(runs[0], 0):
            arms = [[at[s, arm][m] if at[s, arm] else None for s in seeds] for arm in (False, True)]
            d = [b - a for a, b in zip(*arms) if a is not None and b is not None]
            table[m] = dict(control=describe(arms[0]), treatment=describe(arms[1]), difference=describe(d),
                            positive=sum(x > 0 for x in d), negative=sum(x < 0 for x in d))
            if m == PRIMARY[experiment]:
                problems = [f"only {len(d)} defined pairs"] * (len(d) < MIN_PAIRS) + ["prey IDs ran out"] * exhausted
                out["primary"][readout] = dict(measure=m, n_pairs=len(d), differences=d, problems=problems,
                                               p=None if problems else sign_flip_p(d),
                                               p_sign_test=None if problems else sign_test_p(d), **describe(d))
        out["readouts"][readout] = table
    for readout, p in zip(READOUTS, holm([out["primary"][r]["p"] for r in READOUTS])):
        q = out["primary"][readout]
        right_way = q["mean"] is not None and q["mean"] * PREDICTED_SIGN[experiment] > 0
        q["p_holm"] = p
        q["verdict"] = "invalid" if q["problems"] else "met" if p < 0.05 and right_way else "not met"
    return out


def fmt(x):
    if x["mean"] is None:
        return "undefined"
    ci = "" if x["ci"] is None else f" [{x['ci'][0]:.3f}, {x['ci'][1]:.3f}]"
    return f"{x['mean']:.3f}{ci} (n={x['n']})"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("inputs", nargs="+", help="one .jsonl.gz per experiment")
    p.add_argument("--steps", type=int, default=1000)
    p.add_argument("--output", required=True, help="summary .json")
    args = p.parse_args()
    results = {}
    for path in args.inputs:
        with gzip.open(path, "rt") as f:
            runs = [json.loads(line) for line in f]
        res = results[runs[0]["experiment"]] = analyse(runs, args.steps)
        print(f"\n## {res['experiment']}\n{json.dumps(res['extinction'])}")
        for readout in READOUTS:
            q = res["primary"][readout]
            print(f"\n### {readout}: primary {q['measure']} difference {fmt(q)}, p={q['p']}, "
                  f"Holm p={q['p_holm']}, sign test p={q['p_sign_test']}: {q['verdict']} {q['problems']}\n")
            print("| measure | control | treatment | difference | seeds +/- |\n| --- | --- | --- | --- | --- |")
            for m, v in res["readouts"][readout].items():
                print(f"| {m} | {fmt(v['control'])} | {fmt(v['treatment'])} | {fmt(v['difference'])} "
                      f"| {v['positive']}/{v['negative']} |")
    with open(args.output, "w") as f:
        json.dump(results, f, indent=1)


if __name__ == "__main__":
    main()
