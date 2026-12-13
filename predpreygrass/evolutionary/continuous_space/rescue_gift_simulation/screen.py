"""Rescue gifts when a saved predator competes for food: the first check (PREREG.md).

.conda/bin/python -m predpreygrass.evolutionary.continuous_space.rescue_gift_simulation.screen --out <dir> [--workers 28]
"""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from predpreygrass.evolutionary.continuous_space.rescue_gift_simulation import world as w

# ---- registered settings (PREREG.md) ----
WAIT = 2 * int(w.CAL["T"])  # 2,240 steps between births
RULES = (w.Rule(4.0, 5.0, 17.0), w.Rule(4.0, 5.0, 19.0), w.Rule(2.0, 3.0, 19.0))
BURNIN = 40_000
POPS, EVENTS, P_STOP = 60, 2500, 0.05
MARKS = (4000, 8000)
RUNS, STEPS = 100, 500_000
RATIO, MIN_COST, MIN_GROUP = 4.0, 0.01, 0.02
ALPHA = 0.05 / len(RULES)
N_BOOT = 10_000
A_RULE = w.Rule(4.0, 5.0, 10.0)  # reported: today's births, where the paper model gives a ratio of about 1
NEUTRAL_POPS, NEUTRAL_TRIALS, NEUTRAL_STEPS = 20, 50, 2_000_000
EVENT_LIMIT = 50_000_000  # steps per population before the events are given up
SEED = 20_261_213


def seeds(kind: int, arm: int, b: int) -> np.random.Generator:
    return np.random.default_rng([SEED, kind, arm, b])


def draw(r) -> int:
    return int(r.integers(0, 2**32 - 1))


def start(r, wait, rule, giving) -> dict:
    st = w.new(draw(r))
    w.run(st, BURNIN, wait, draw(r), rule, giving)
    return st


# ---- tasks ----
def group_run(rule, giving, wait, r) -> dict:
    st = start(r, wait, rule, giving)
    o = w.run(st, STEPS, wait, draw(r), rule, giving)
    return {"alive": st["n"], "steps": o["steps"], **{k: o[k] for k in w.STATS}}


def one_gift(rule, giving, wait, r, events) -> dict:
    """At sampled moments a gift is due: the same world with and without that one gift. Births of the receiver, the
    giver and all others afterwards (with minus without), summed over events."""
    st = start(r, wait, rule, giving)
    diff = np.zeros((len(MARKS), 3))
    n = used = 0
    while n < events and st["n"] and used < EVENT_LIMIT:
        o = w.run(st, EVENT_LIMIT - used, wait, draw(r), rule, giving, P_STOP)
        used += o["steps"]
        if o["event"] is None:
            break
        focal = [int(st["ident"][i]) for i in o["event"]]
        s = draw(r)
        for sign in (1, -1):
            c = w.copy(st)
            w.finish(c, o["event"], rule, sign > 0, giving)
            b = w.run(c, MARKS[-1], wait, s, rule, giving, 0.0, focal, MARKS)["born"].astype(float)
            b[:, 2] -= b[:, 0] + b[:, 1]
            diff += sign * b
        n += 1
        w.finish(st, o["event"], rule, giving, giving)  # the main line keeps to its own rule
    return {"events": n, "diff": diff.tolist()}


def neutral(r) -> list:
    out = []
    st = start(r, WAIT, w.NO_RULE, False)
    for _ in range(NEUTRAL_TRIALS):
        w.run(st, 5000, WAIT, draw(r))
        if not st["n"]:
            break
        c = w.copy(st)
        c["label"][:] = 0
        c["label"][int(r.integers(st["n"]))] = 1
        o = w.run(c, NEUTRAL_STEPS, WAIT, draw(r), watch=True)
        k = int(c["label"][: c["n"]].sum())
        out.append(["extinct" if not c["n"] else "fixed" if k == c["n"] else "lost" if not k else "unresolved", o["steps"]])
    return out


def tasks() -> list[tuple]:
    t = [("none", 0, b) for b in range(RUNS)]
    t += [("all", i, b) for i in range(len(RULES)) for b in range(RUNS)]
    t += [(k, i, b) for k in ("rare", "common") for i in range(len(RULES)) for b in range(POPS)]
    t += [("today", 0, b) for b in range(POPS)] + [("neutral", 0, b) for b in range(NEUTRAL_POPS)]
    return t


KINDS = ("none", "all", "rare", "common", "today", "neutral")


def one(task) -> dict:
    kind, i, b = task
    r = seeds(KINDS.index(kind), i, b)
    if kind in ("none", "all"):
        out = group_run(RULES[i], kind == "all", WAIT, r)
    elif kind in ("rare", "common"):
        out = one_gift(RULES[i], kind == "common", WAIT, r, EVENTS)
    elif kind == "today":
        out = one_gift(A_RULE, False, 0, r, EVENTS)
    else:
        out = neutral(r)
    return {"kind": kind, "i": i, "b": b, "r": out}


# ---- judging ----
def interval(x, alpha=ALPHA) -> list[float]:
    return [float(np.mean(x[0])), *map(float, np.quantile(x[1], [alpha / 2, 1 - alpha / 2]))]


def state(ci, bar) -> str:
    """Estimate and interval against a bar."""
    if not np.all(np.isfinite(ci)):
        return "UNRESOLVED"
    return "YES" if ci[1] >= bar else "NO" if ci[2] < bar else "UNRESOLVED"


def gift_summary(rows, mark=0) -> dict:
    """Mean change in births per gift, populations resampled."""
    rows = [r for r in rows if r["events"]]
    n = np.array([r["events"] for r in rows], float)
    if len(rows) < 2:
        return {"populations": len(rows), "events": int(n.sum()), "valid": False}
    d = np.array([r["diff"][mark] for r in rows])
    pick = np.random.default_rng(0).integers(0, len(rows), (N_BOOT, len(rows)))
    tot = n[pick].sum(1)
    m, bm = d.sum(0) / n.sum(), d[pick].sum(1) / tot[:, None]
    benefit, cost, others = (m[0], bm[:, 0]), (-m[1], -bm[:, 1]), (m[2], bm[:, 2])
    # ratio >= RATIO is judged as benefit - RATIO x cost >= 0, which stays defined when the cost is near 0
    margin = (m[0] + RATIO * m[1], bm[:, 0] + RATIO * bm[:, 1])
    return {
        "populations": len(rows), "events": int(n.sum()), "valid": bool(len(rows) >= 0.75 * POPS and n.sum() >= 0.75 * POPS * EVENTS),
        "benefit": interval(benefit), "cost": interval(cost), "others": interval(others),
        "everybody": interval((m.sum(), bm.sum(1))), "ratio": float(m[0] / -m[1]) if m[1] < 0 else None,
        "margin": interval(margin),
    }


def group_summary(with_, without) -> dict:
    """Predators alive, all giving against none giving (independent runs; a population that died out counts as it is)."""
    a, b = (np.array([r["people"] / STEPS for r in x]) for x in (with_, without))
    g = np.random.default_rng(0)
    ba, bb = (x[g.integers(0, len(x), (N_BOOT, len(x)))].mean(1) for x in (a, b))
    tot = lambda x, k: sum(r[k] for r in x)  # noqa: E731
    per = {
        n: {"predators": float(v.mean()), "births_per_1000_steps": 1000 * tot(x, "births") / tot(x, "steps"),
            "wasted": tot(x, "wasted") / tot(x, "eaten"), "mean_life": tot(x, "people") / max(tot(x, "deaths"), 1),
            "gifts_per_birth": tot(x, "gifts") / max(tot(x, "births"), 1), "extinct": sum(r["alive"] == 0 for r in x),
            "rich": tot(x, "rich") / tot(x, "people"),
            "eaten_per_step": tot(x, "eaten") / tot(x, "steps")}
        for n, v, x in (("all", a, with_), ("none", b, without))
    }
    return {"gain": interval((a.mean() / b.mean() - 1, ba / bb - 1)), **per}


def judge(results) -> dict:
    def rows(kind, i=0):
        return [x["r"] for x in sorted((x for x in results if x["kind"] == kind and x["i"] == i), key=lambda x: x["b"])]

    out = {}
    for i, rule in enumerate(RULES):
        g = group_summary(rows("all", i), rows("none"))
        q = {"rule": rule._asdict(), "group": g, "group_state": state(g["gain"], MIN_GROUP)}
        for k in ("rare", "common"):
            s = gift_summary(rows(k, i))
            q[k] = {**s, "later": gift_summary(rows(k, i), 1)}
            q[k]["ratio_state"] = state(s["margin"], 0.0) if s["valid"] else "UNRESOLVED"
            q[k]["cost_state"] = state(s["cost"], MIN_COST) if s["valid"] else "UNRESOLVED"
        single = [q[k][f] for k in ("rare", "common") for f in ("ratio_state", "cost_state")]
        q["single_state"] = combine(single)
        q["state"] = combine([q["group_state"], q["single_state"]])
        out["_".join(f"{v:g}" for v in rule)] = q
    states = [q["state"] for q in out.values()]
    t = [x for r in rows("neutral") for x in r]
    return {
        "rules": out,
        "outcome": "PASSED" if "YES" in states else "INCONCLUSIVE" if "UNRESOLVED" in states else "NOT PASSED",
        "today": gift_summary(rows("today")),
        "neutral": {"trials": len(t), **{k: sum(x[0] == k for x in t) for k in ("fixed", "lost", "unresolved", "extinct")},
                    "longest_resolved": max((x[1] for x in t if x[0] in ("fixed", "lost")), default=None)},
    }


def combine(states) -> str:
    return "NO" if "NO" in states else "UNRESOLVED" if "UNRESOLVED" in states else "YES"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=28)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=False)
    todo, results, t0 = tasks(), [], time.time()
    np.random.default_rng(1).shuffle(todo)
    with ProcessPoolExecutor(a.workers) as pool, (a.out / "results.jsonl").open("w") as f:
        for n, job in enumerate(as_completed([pool.submit(one, (k, int(i), int(b))) for k, i, b in todo]), 1):
            try:
                x = job.result()
            except BaseException:
                pool.shutdown(wait=False, cancel_futures=True)  # no further tasks after a failure
                raise
            results.append(x)
            f.write(json.dumps(x) + "\n")
            f.flush()
            if n % 50 == 0:
                print(f"{n}/{len(todo)} tasks, {(time.time() - t0) / 60:.1f} min", flush=True)
    v = judge(results)
    (a.out / "verdict.json").write_text(json.dumps(v, indent=1))
    print("done", v["outcome"])


if __name__ == "__main__":
    main()
