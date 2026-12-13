"""Registered run and verdict; see PREREG.md. Usage: python -m ...stag_hunt_inherited_defectors.run [--workers 28]"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from predpreygrass.evolutionary.discrete_space.stag_hunt_inherited_defectors.world import ARMS, load_policies, simulate

DATA = Path(__file__).parent / "data"
FIRST_SEED = 10_000
N_SEEDS = 600
MARK_AT = 300
STEPS = 1000
POOL = 20_000
MIN_SEEDS = 60
CHEATERS = ("refuse", "opportunist")
MARGIN = 1.10  # an offspring ratio below this is "no meaningful advantage"
MAX_PAYS = 0.10
_policies = None


def job(task):
    global _policies
    seed, arm = task
    if _policies is None:
        import torch

        torch.set_num_threads(1)
        _policies = load_policies()
    return simulate(seed, arm, _policies, steps=STEPS, mark_at=MARK_AT, pool=POOL)


def ratio_ci(num, den, n_num, n_den, *, draws=10_000, seed=1, level=95.0):
    """Ratio of mean offspring per founder, with an interval from resampling whole seeds."""
    num, den, n_num, n_den = (np.asarray(v, float) for v in (num, den, n_num, n_den))
    if den.sum() == 0:
        return None
    idx = np.random.default_rng(seed).integers(len(num), size=(draws, len(num)))
    with np.errstate(divide="ignore", invalid="ignore"):
        boot = (num[idx].sum(1) / n_num[idx].sum(1)) / (den[idx].sum(1) / n_den[idx].sum(1))
    lo, hi = np.percentile(boot, [50 - level / 2, 50 + level / 2])
    return [float((num.sum() / n_num.sum()) / (den.sum() / n_den.sum())), float(lo), float(hi)]


def judge(results, n_seeds=N_SEEDS):
    by = {(r["seed"], r["arm"]): r for r in results}
    complete = len(by) == len(results) == n_seeds * len(ARMS)
    seeds = sorted(s for s, arm in by if arm == "label" and by[s, arm]["marked_founders"])
    seeds = [s for s in seeds if all((s, a) in by and by[s, a]["marked_founders"] for a in ARMS)]
    same_founders = all(by[s, a]["founder_ids"] == by[s, "label"]["founder_ids"] for s in seeds for a in ARMS)
    out = {"complete": complete, "usable_seeds": len(seeds), "blocked": sum(r["blocked"] for r in results)}
    if not seeds:
        return {**out, "reading": "invalid"}

    def births(arm, key="marked_founders"):
        return [sum(row[0] for row in by[s, arm][key]) for s in seeds]

    def count(arm, key="marked_founders"):
        return [len(by[s, arm][key]) for s in seeds]

    def end_share(arm, among):
        return np.array([by[s, arm]["marked_end"] / by[s, arm]["predators_end"] for s in among])

    out["offspring_per_founder"] = {a: sum(births(a)) / sum(count(a)) for a in ARMS}
    out["offspring_ratio"] = {a: ratio_ci(births(a), births("label"), count(a), count("label")) for a in CHEATERS}
    # Within the same world: marked founders against the unmarked predators alive at the same moment.
    out["within_world_ratio"] = {
        a: ratio_ci(births(a), births(a, "other_founders"), count(a), count(a, "other_founders")) for a in CHEATERS
    }
    out["neutral_check"] = ratio_ci(
        births("label"),
        births("label", "other_founders"),
        count("label"),
        count("label", "other_founders"),
        level=99.0,
    )
    out["lineage_alive"] = {a: float(np.mean([by[s, a]["marked_end"] > 0 for s in seeds])) for a in ARMS}
    out["predators_extinct"] = {a: float(np.mean([by[s, a]["predators_end"] == 0 for s in seeds])) for a in ARMS}
    out["share_difference"] = {}
    for a in CHEATERS:
        both = [s for s in seeds if by[s, a]["predators_end"] and by[s, "label"]["predators_end"]]
        if not both:
            out["share_difference"][a] = None
            continue
        own, ref = end_share(a, both), end_share("label", both)
        idx = np.random.default_rng(2).integers(len(both), size=(10_000, len(both)))
        lo, hi = np.percentile((own - ref)[idx].mean(1), [2.5, 97.5])
        out["share_difference"][a] = {
            "seeds": len(both),
            "cheater": float(own.mean()),
            "label": float(ref.mean()),
            "difference": [float((own - ref).mean()), float(lo), float(hi)],
        }
    label = [by[s, "label"]["temptation"] for s in seeds]
    n = sum(t["joined_n"] for t in label)
    out["refusing_pays_share"] = sum(t["joined_pays"] for t in label) / n if n else None
    out["refusing_mean_gain"] = sum(t["joined_gain"] for t in label) / n if n else None

    ratios = [out[k][a] for k in ("offspring_ratio", "within_world_ratio") for a in CHEATERS]
    neutral = out["neutral_check"]
    valid = (
        complete
        and same_founders
        and len(seeds) >= MIN_SEEDS
        and n > 0
        and not out["blocked"]
        and neutral is not None
        and neutral[1] <= 1 <= neutral[2]
        and all(ratios)
    )
    if not valid:
        out["reading"] = "invalid"
        return out
    out["selected_out"] = {
        a: bool(
            out["offspring_ratio"][a][2] < 1
            and out["within_world_ratio"][a][2] < 1
            and out["share_difference"][a]
            and out["share_difference"][a]["difference"][2] < 0
        )
        for a in CHEATERS
    }
    if any(r[1] > 1 for r in ratios):
        out["reading"] = "cheating pays"
    elif (
        all(r[2] < MARGIN for r in ratios)
        and out["refusing_pays_share"] <= MAX_PAYS
        and out["refusing_mean_gain"] < 0
    ):
        out["reading"] = "no temptation found"
    else:
        out["reading"] = "unclear"
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=28)
    args = ap.parse_args()
    DATA.mkdir(exist_ok=True)
    path = DATA / "results.jsonl"
    results = [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []
    done = {(r["seed"], r["arm"]) for r in results}
    tasks = [(FIRST_SEED + i, a) for i in range(N_SEEDS) for a in ARMS if (FIRST_SEED + i, a) not in done]
    start = time.time()
    with ProcessPoolExecutor(args.workers) as ex, path.open("a") as f:
        futures = [ex.submit(job, t) for t in tasks]
        try:
            for i, fut in enumerate(as_completed(futures), 1):
                r = fut.result()
                results.append(r)
                f.write(json.dumps(r) + "\n")
                f.flush()
                if i % 100 == 0 or i == len(tasks):
                    print(f"{i}/{len(tasks)} runs, {(time.time() - start) / 60:.1f} min", flush=True)
        except BaseException:
            ex.shutdown(wait=False, cancel_futures=True)
            raise
    verdict = judge(results)
    (DATA / "verdict.json").write_text(json.dumps(verdict, indent=1) + "\n")
    print("reading:", verdict["reading"])


if __name__ == "__main__":
    main()
