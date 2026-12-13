"""Registered run and verdict; see PREREG.md. Usage: python -m ...stag_hunt_bystander_share.run [--workers 10]"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from predpreygrass.evolutionary.discrete_space.stag_hunt_bystander_share.world import ARMS, SHARES, load_policies, simulate_seed
from predpreygrass.evolutionary.discrete_space.stag_hunt_inherited_defectors.run import ratio_ci

DATA = Path(__file__).parent / "data"
FIRST_SEED = 20_000
N_SEEDS = 400
MARK_AT = 300
STEPS = 1000
POOL = 20_000
MIN_SEEDS = 60
MIN_PAIRS = 30  # seeds with predators alive at the end in both arms, for the share difference
CHEATERS = ("refuse", "opportunist", "calculator")
REFERENCE = 0.10
MIN_PAYS = 0.10  # temptation bar: refusing pays in at least this share of the joiners' encounters
REFERENCE_MAX_PAYS = 0.01  # the earlier check found 0.0009
EARLIER_OPPORTUNIST = (0.63, 0.81)  # the earlier interval of the opportunist's ratio against the same predators
JOIN_COST = 0.2  # team_capture_join_cost of the saved configuration; reported next to the energy received
INTERIM_AT = N_SEEDS // 2
INTERIM_MIN_SEEDS = 30
_policies = None


def job(seed):
    global _policies
    if _policies is None:
        import torch

        torch.set_num_threads(1)
        _policies = load_policies()
    return simulate_seed(seed, _policies, steps=STEPS, mark_at=MARK_AT, pool=POOL)


def finite(ci):
    return ci is not None and bool(np.all(np.isfinite(ci)))


def mean_ci(total, count, *, draws=10_000, seed=3):
    """Mean of per-seed totals over per-seed counts, with a 95% interval from resampling whole seeds."""
    total, count = np.asarray(total, float), np.asarray(count, float)
    if count.sum() == 0:
        return None
    idx = np.random.default_rng(seed).integers(len(total), size=(draws, len(total)))
    with np.errstate(divide="ignore", invalid="ignore"):
        boot = total[idx].sum(1) / count[idx].sum(1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return [float(total.sum() / count.sum()), float(lo), float(hi)]


def group(results):
    """Rows per seed -> (rows by (seed, share, arm), usable seeds, complete, same founders in all copies)."""
    per_seed: dict[int, list] = {}
    for r in results:
        per_seed.setdefault(r["seed"], []).append(r)
    cells = {(f, a) for f in SHARES for a in ARMS}
    by, seeds, complete, same_founders = {}, [], True, True
    for s, rows in sorted(per_seed.items()):
        if len(rows) == 1 and not rows[0]["usable"]:
            continue
        if len(rows) != len(cells) or {(r.get("share"), r.get("arm")) for r in rows} != cells or not all(r["usable"] for r in rows):
            complete = False
            continue
        seeds.append(s)
        same_founders = same_founders and all(r["founder_ids"] == rows[0]["founder_ids"] for r in rows)
        by.update({(s, r["share"], r["arm"]): r for r in rows})
    return per_seed, by, seeds, complete, same_founders


def refusing_pays(by, seeds, share):
    """Measure 1: label arm, unmarked predators, encounters after the mark."""
    tempt = [by[s, share, "label"]["after"]["temptation"] for s in seeds]
    out = {}
    for prefix, name in (("", "all_prey"), ("large_", "large_prey")):
        n = sum(t[prefix + "joined_n"] for t in tempt)
        free_n = sum(t[prefix + "free_n"] for t in tempt)
        out[name] = {
            "joiner_encounters": n,
            "pays_share": sum(t[prefix + "joined_pays"] for t in tempt) / n if n else None,
            "not_needed_share": free_n / n if n else None,
            "gain_not_needed": mean_ci([t[prefix + "free_gain"] for t in tempt], [t[prefix + "free_n"] for t in tempt]),
            "gain_all": sum(t[prefix + "joined_gain"] for t in tempt) / n if n else None,
        }
    t = out["all_prey"]
    gain = t["gain_not_needed"] if finite(t["gain_not_needed"]) else None
    if not t["joiner_encounters"]:
        bar = "unclear"
    elif t["pays_share"] < MIN_PAYS or (gain and gain[2] < 0):
        bar = "below"
    elif gain and gain[1] > 0:
        bar = "passed"
    else:
        bar = "unclear"
    return {**out, "bar": bar}


def judge_share(by, seeds, share):
    """Everything measured at one share. `by` maps (seed, share, arm) to a row; `seeds` are the usable seeds."""

    def row(s, arm):
        return by[s, share, arm]

    def births(arm, key="marked_founders"):
        return [sum(r[0] for r in row(s, arm)[key]) for s in seeds]

    def count(arm, key="marked_founders"):
        return [len(row(s, arm)[key]) for s in seeds]

    out = {"offspring_per_founder": {a: sum(births(a)) / sum(count(a)) for a in ARMS}}
    out["offspring_ratio"] = {a: ratio_ci(births(a), births("label"), count(a), count("label")) for a in CHEATERS}
    # Within the same world: marked founders against the unmarked predators alive at the same moment.
    out["within_world_ratio"] = {
        a: ratio_ci(births(a), births(a, "other_founders"), count(a), count(a, "other_founders")) for a in CHEATERS
    }
    out["neutral_check"] = ratio_ci(
        births("label"), births("label", "other_founders"), count("label"), count("label", "other_founders"), level=99.0
    )
    out["lineage_alive"] = {a: float(np.mean([row(s, a)["marked_end"] > 0 for s in seeds])) for a in ARMS}
    out["predators_extinct"] = {a: float(np.mean([row(s, a)["predators_end"] == 0 for s in seeds])) for a in ARMS}
    out["share_difference"] = {}
    for a in CHEATERS:
        both = [s for s in seeds if row(s, a)["predators_end"] and row(s, "label")["predators_end"]]
        if not both:
            out["share_difference"][a] = None
            continue
        own = np.array([row(s, a)["marked_end"] / row(s, a)["predators_end"] for s in both])
        ref = np.array([row(s, "label")["marked_end"] / row(s, "label")["predators_end"] for s in both])
        idx = np.random.default_rng(2).integers(len(both), size=(10_000, len(both)))
        lo, hi = np.percentile((own - ref)[idx].mean(1), [2.5, 97.5])
        out["share_difference"][a] = {
            "seeds": len(both),
            "cheater": float(own.mean()),
            "label": float(ref.mean()),
            "difference": [float((own - ref).mean()), float(lo), float(hi)],
        }
    out["refusing_pays"] = refusing_pays(by, seeds, share)

    # Reported only.
    out["join_rate_after"] = {}
    out["intake_per_step"] = {}
    for a in ARMS:
        after = [row(s, a)["after"] for s in seeds]
        total = sum(c["total"] for c in after)
        out["join_rate_after"][a] = sum(c["join_steps"] for c in after) / total if total else None
        intake = {k: sum(c["intake"][k] for c in after) for k in after[0]["intake"]}
        out["intake_per_step"][a] = {
            who: {
                "as_joiner": intake[who + "_join"] / intake[who + "_steps"],
                "as_refuser": intake[who + "_ride"] / intake[who + "_steps"],
                "joining_cost": JOIN_COST * intake[who + "_joins"] / intake[who + "_steps"],
            }
            if intake[who + "_steps"]
            else None
            for who in ("marked", "other")
        }
    label_after = [row(s, "label")["after"]["catches"] for s in seeds]
    out["catches_label"] = {k: sum(c[k] for c in label_after) for k in label_after[0]}

    ratios = [out[k][a] for k in ("offspring_ratio", "within_world_ratio") for a in CHEATERS]
    neutral = out["neutral_check"]
    out["usable"] = bool(
        out["refusing_pays"]["all_prey"]["joiner_encounters"]
        and finite(neutral)
        and neutral[1] <= 1 <= neutral[2]
        and all(r is not None for r in ratios)
    )
    out["state"] = {}
    for a in CHEATERS:
        ra, rb, diff = out["offspring_ratio"][a], out["within_world_ratio"][a], out["share_difference"][a]
        d = diff["difference"] if diff and diff["seeds"] >= MIN_PAIRS else None
        if not (finite(ra) and finite(rb) and finite(d)):
            out["state"][a] = "neither"
        elif ra[2] < 1 and rb[2] < 1 and d[2] < 0:
            out["state"][a] = "selected out"
        elif ra[1] > 1 and rb[1] > 1 and d[1] > 0:
            out["state"][a] = "spreads"
        else:
            out["state"][a] = "neither"
    return out


def judge(results, n_seeds=N_SEEDS, first_seed=None):
    per_seed, by, seeds, complete, same_founders = group(results)
    complete = complete and len(per_seed) == n_seeds
    if first_seed is not None:
        complete = complete and set(per_seed) == set(range(first_seed, first_seed + n_seeds))
    out = {
        "complete": complete,
        "same_founders": same_founders,
        "usable_seeds": len(seeds),
        "blocked": sum(r["blocked"] for r in results),
    }
    if not seeds:
        return {**out, "reading": "invalid"}
    out["shares"] = {str(f): judge_share(by, seeds, f) for f in SHARES}
    ref = out["shares"][str(REFERENCE)]
    out["unusable_shares"] = [f for f in SHARES if not out["shares"][str(f)]["usable"]]
    if not (complete and same_founders and len(seeds) >= MIN_SEEDS and not out["blocked"] and ref["usable"]):
        out["reading"] = "invalid"
        return out
    t, opp = ref["refusing_pays"]["all_prey"], ref["offspring_ratio"]["opportunist"]
    out["reference_reproduced"] = bool(
        t["pays_share"] <= REFERENCE_MAX_PAYS
        and t["gain_all"] < 0
        and ref["state"]["refuse"] == ref["state"]["opportunist"] == "selected out"
        and opp[1] <= EARLIER_OPPORTUNIST[1]
        and opp[2] >= EARLIER_OPPORTUNIST[0]
    )
    if not out["reference_reproduced"]:
        out["reading"] = "reference not reproduced"
        return out
    usable = [f for f in SHARES if out["shares"][str(f)]["usable"]]
    bars = {f: out["shares"][str(f)]["refusing_pays"]["bar"] for f in usable}
    passing = [f for f in usable if bars[f] == "passed"]
    spreading = [f for f in usable if "spreads" in out["shares"][str(f)]["state"].values()]
    out["bar"] = {str(f): bars[f] for f in usable}
    out["lowest_passing_share"] = min(passing) if passing else None
    if not passing:
        out["reading"] = "unclear" if "unclear" in bars.values() else "no share passes the temptation bar"
        return out
    out["control_share"] = min(spreading) if spreading else None
    states = out["shares"][str(min(passing))]["state"]
    out["reading"] = (
        "candidate" if all(v == "selected out" for v in states.values()) else "refusing pays, cheaters not kept out"
    )
    return out


def interim(results):
    """The registered interim check, on the reference share only. Returns the reasons to stop (empty: go on)."""
    _, by, seeds, complete, same_founders = group(results)
    reasons = []
    if not complete:
        reasons.append("a run is missing")
    if sum(r["blocked"] for r in results):
        reasons.append("a birth was blocked")
    if not same_founders:
        reasons.append("marked founders differ between the copies of a seed")
    if len(seeds) < INTERIM_MIN_SEEDS:
        reasons.append(f"only {len(seeds)} usable seeds")
    else:
        pays = refusing_pays(by, seeds, REFERENCE)["all_prey"]["pays_share"]
        if pays is None or pays > REFERENCE_MAX_PAYS:
            reasons.append(f"at the reference share refusing would have paid in {pays} of the joiners' encounters")
    return reasons


def load_results(path):
    """Finished seeds from an earlier start. A broken last line and seeds with rows missing are dropped (and redone)."""
    if not path.exists():
        return []
    rows = []
    lines = path.read_text().splitlines()
    for i, line in enumerate(lines):
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            if i != len(lines) - 1:
                raise
    per_seed, by, seeds, _, _ = group(rows)
    whole = set(seeds) | {s for s, r in per_seed.items() if len(r) == 1 and not r[0]["usable"]}
    kept = [r for r in rows if r["seed"] in whole]
    if len(kept) != len(lines):
        path.write_text("".join(json.dumps(r) + "\n" for r in kept))
    return kept


def kill_workers(ex):
    """Stop the pool at once: running seeds are abandoned (their rows were not written)."""
    processes = list((getattr(ex, "_processes", None) or {}).values())
    ex.shutdown(wait=False, cancel_futures=True)
    for proc in processes:
        proc.terminate()


def execute(path, seeds, job_fn=job, workers=10, interim_at=INTERIM_AT, pool=ProcessPoolExecutor):
    """Run the seeds not yet in `path`. Returns (all rows, reasons the interim check gave to stop).

    The interim check is made once, when `interim_at` seeds are finished; its outcome is kept beside the results, so
    a restart neither skips nor repeats it.
    """
    note = path.with_name("interim.json")
    results = load_results(path)
    done = {r["seed"] for r in results}
    checked = json.loads(note.read_text()) if note.exists() else None

    def check():
        reasons = interim(results)
        note.write_text(json.dumps({"seeds_finished": len(done), "stop": reasons}) + "\n")
        print("interim check:", "; ".join(reasons) if reasons else "passed", flush=True)
        return reasons

    if checked is None and len(done) >= interim_at:
        checked = {"stop": check()}
    if checked and checked["stop"]:
        return results, checked["stop"]
    tasks = [s for s in seeds if s not in done]
    start = time.time()
    with pool(workers) as ex, path.open("a") as f:
        futures = [ex.submit(job_fn, t) for t in tasks]
        try:
            for i, fut in enumerate(as_completed(futures), 1):
                rows = fut.result()
                results.extend(rows)
                done.add(rows[0]["seed"])
                f.write("".join(json.dumps(r) + "\n" for r in rows))
                f.flush()
                if i % 10 == 0 or i == len(tasks):
                    print(f"{len(done)}/{len(seeds)} seeds, {(time.time() - start) / 60:.1f} min", flush=True)
                if checked is None and len(done) >= interim_at:
                    checked = {"stop": check()}
                    if checked["stop"]:
                        kill_workers(ex)
                        return results, checked["stop"]
        except BaseException:
            kill_workers(ex)
            raise
    return results, []


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=10)
    args = ap.parse_args()
    DATA.mkdir(exist_ok=True)
    seeds = [FIRST_SEED + i for i in range(N_SEEDS)]
    results, stop = execute(DATA / "results.jsonl", seeds, workers=args.workers)
    if stop:
        finished = len({r["seed"] for r in results})
        verdict = {"reading": "stopped at the interim check", "reasons": stop, "seeds_finished": finished}
    else:
        verdict = judge(results, N_SEEDS, FIRST_SEED)
    (DATA / "verdict.json").write_text(json.dumps(verdict, indent=1) + "\n")
    print("reading:", verdict["reading"])
    return 1 if stop else 0


if __name__ == "__main__":
    sys.exit(main())
