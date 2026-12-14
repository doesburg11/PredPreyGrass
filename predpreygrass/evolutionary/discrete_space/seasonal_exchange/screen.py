"""The registered screen (PREREG.md): hunters and gatherers, seasons and stored fruit. Is a gift worth enough to repay its cost?

    .conda/bin/python -m predpreygrass.evolutionary.discrete_space.seasonal_exchange.screen --out <dir> [--workers 28]
"""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from predpreygrass.evolutionary.discrete_space.direct_reciprocity_two_foods.screen import LOG_TAIL, boot, draw, returns
from predpreygrass.evolutionary.discrete_space.seasonal_exchange import world as w
from predpreygrass.evolutionary.discrete_space.specialist_exchange.screen import cell, versus, worth

# ---- registered settings (PREREG.md) ----
SEED = 20_261_219
YEAR = 800
SPECIAL, SEASONS = {"gap": 0.475}, {"year": YEAR, "swing": 0.5, "opposite": True}
GROUPS = {"main": SPECIAL | SEASONS, "equal": {"gap": 0.0} | SEASONS, "steady": SPECIAL}  # steady: specialists without seasons
POPS = {"main": 200, "equal": 100, "steady": 100}
PLACES, WORLDS, KINDS = ("near", "random"), ("always", "never"), ("lasts", "gifts")
STEPS = (("lasts", "never", tuple(GROUPS)), ("gifts", "always", tuple(GROUPS)), ("gifts", "never", ("main",)))
LAST_RUNS, LAST_STEPS, LAST_BLOCKS, LAST_FROM, MIN_N, MEAN_N = 20, 20_000, 10, 2, 50, 150
BURNIN, LOG_STEPS, LOG_ROOM = 5 * YEAR, 8 * YEAR + LOG_TAIL, 2_000_000  # returns of requests from 8 whole years
GIFTS, GAP, FOLLOW, COMPLETE = 400, 20, 8_000, 0.95


def par(group, place) -> w.Par:
    return w.Par(arrive=4.0, fruits=6_400, grasses=6_400, size=200, local=place == "near", kinds=True, rest=100, fruit_cap=36.0, ahead=True, **GROUPS[group])


def new(seed, p, gene=w.NEVER) -> dict:
    return w.new(seed, p, gene, n=600, q=4_000)


def lasts(group, place, _, r) -> dict:
    """Without giving."""
    p = par(group, place)
    st = new(draw(r), p)
    o = w.run(st, LAST_STEPS, draw(r), p, blocks=LAST_BLOCKS)["out"][LAST_FROM:]
    here = max(o[:, 0].sum(), 1)
    return {"min": float(o[:, 12].min()) if st["n"] else 0.0, "mean": float(o[:, 0].mean() * LAST_BLOCKS / LAST_STEPS),
            "own_spare": float(o[:, 26].sum() / here), "other_spare": float(o[:, 27].sum() / here)}


def gifts(group, place, world, r) -> dict:
    """The same request granted and refused; births of both counted until both are dead.
    Each gift weighs as many as there were requests in its step, so that B and C are means over requests, as w is, also when seasons differ.
    `lean_*`: requests for fruit while little fruit ripens."""
    p = par(group, place)
    st = new(draw(r), p, {"never": w.NEVER, "always": w.ALWAYS}[world])
    w.run(st, BURNIN, draw(r), p)
    o = w.run(st, LOG_STEPS, draw(r), p, log=LOG_ROOM)
    if len(o["log"]) == LOG_ROOM:
        raise RuntimeError("request log full")
    s = o["out"][0]
    out = {**returns(o["log"], st["now"]), "asked": float(s[1]), "deaths": float(s[5]), "kin": int(o["log"][:, 5].sum()), "n": float(s[0] / LOG_STEPS),
           "caught": float(s[16]), "picked": float(s[17]), "pairs": 0, "weight": 0.0, "b": 0.0, "c": 0.0, "own": 0.0, "fruit": 0.0, "unfinished": 0,
           "lean_weight": 0.0, "lean_b": 0.0, "lean_c": 0.0}
    for _ in range(GIFTS):
        w.run(st, GAP, draw(r), p)
        for _ in range(200):
            if not st["n"]:
                return out
            seed, trial = draw(r), w.copy(st)
            log = w.run(trial, 1, seed, p, log=2_000)["log"]
            if len(log):
                break
            st = trial
        else:
            return out
        t = log[int(r.integers(len(log)))]
        giver = int(np.flatnonzero(st["pi"][: st["n"], 0] == t[1])[0])
        born = []
        for grant in (1, 0):
            c = w.copy(st)
            o = w.run(c, FOLLOW, seed, p, force=(t[1], t[2], grant), watch=(t[1], t[2]))
            born.append(o["born"])
            out["unfinished"] += o["steps"] == FOLLOW
        b, c = float(born[0][1] - born[1][1]), float(born[1][0] - born[0][0])
        lean = t[4] == 1 and st["now"] % YEAR >= YEAR // 2
        out["pairs"] += 1
        for k, x in (("weight", 1), ("b", b), ("c", c), ("own", st["pi"][giver, 12] == t[4]), ("fruit", t[4] == 1),
                     ("lean_weight", lean), ("lean_b", b * lean), ("lean_c", c * lean)):
            out[k] += float(x) * len(log)
    return out


def count(kind, group) -> int:
    return LAST_RUNS if kind == "lasts" else POPS[group]


def tasks(kind, world, groups) -> list[tuple]:
    return [(kind, g, f, world, b) for g in groups for f in PLACES for b in range(count(kind, g))]


def one(task) -> dict:
    kind, group, place, world, b = task
    r = np.random.default_rng([SEED, KINDS.index(kind), list(GROUPS).index(group), PLACES.index(place), WORLDS.index(world), b])
    return {"kind": kind, "group": group, "place": place, "world": world, "b": b, "r": {"lasts": lasts, "gifts": gifts}[kind](group, place, world, r)}


# ---- judging
def judge_lasts(rows) -> dict:
    out = {}
    for g in GROUPS:
        for f in PLACES:
            v = cell(rows, LAST_RUNS, kind="lasts", group=g, place=f)
            out[f"{g}/{f}"] = {"min": float(v["min"].min()), "mean": float(v["mean"].mean()), "own_spare": float(v["own_spare"].mean()),
                               "other_spare": float(v["other_spare"].mean()), "lasts": bool(v["min"].min() >= MIN_N and v["mean"].mean() >= MEAN_N)}
    return {"cells": out, "passed": all(d["lasts"] for d in out.values())}


def judge_gifts(rows, worlds) -> dict:
    per = {"B": lambda b, c, n, q, t: b / np.maximum(n, 1), "C": lambda b, c, n, q, t: c / np.maximum(n, 1), "wB - C": worth}
    out, cols = {}, {}
    for a in worlds:
        for g in GROUPS if a == "always" else ("main",):
            for f in PLACES:
                v = cell(rows, POPS[g], kind="gifts", group=g, place=f, world=a)
                cols[g, f, a] = k = [v[q] for q in ("b", "c", "weight", "returned", "turns")]
                t = {q: float(x.sum()) for q, x in v.items()}
                pairs, lean = max(t["weight"], 1), max(t["lean_weight"], 1)
                d = {"B": t["b"] / pairs, "C": t["c"] / pairs, "ratio": t["b"] / t["c"] if t["c"] > 0 else None, "w": t["returned"] / max(t["turns"], 1),
                     "per_life": t["asked"] / max(t["deaths"], 1), "kin": t["kin"] / max(t["asked"], 1), "own": t["own"] / pairs, "fruit": t["fruit"] / pairs,
                     "lean": t["lean_weight"] / pairs, "lean_B": t["lean_b"] / lean, "lean_C": t["lean_c"] / lean, "n": float(v["n"].mean()),
                     "caught": float(v["caught"].mean()), "picked": float(v["picked"].mean()), "unfinished": t["unfinished"] / max(2 * t["pairs"], 1),
                     "limits": {q: boot(*k, f=x) for q, x in per.items()}}
                d["marks"] = {"costly": d["limits"]["C"][0] > 0, "enough populations complete": bool((v["pairs"] == GIFTS).mean() >= COMPLETE)}
                if a == "always":
                    d["marks"]["repaid"] = d["limits"]["wB - C"][0] > 0
                out[f"{g}/{f}/{a}"] = d
    more = {g: {f: {q: versus(cols["main", f, "always"], cols[g, f, "always"], x) for q, x in per.items()} for f in PLACES} for g in ("equal", "steady")}
    full = {g: all(out[f"{h}/{f}/always"]["marks"]["enough populations complete"] for h in ("main", g) for f in PLACES) for g in more}
    return {"cells": out, "main_minus": more, "passed": all(all(d["marks"].values()) for k, d in out.items() if k.startswith("main/")),
            "main_better_than": {g: full[g] and all(m["wB - C"][0] > 0 for m in more[g].values()) for g in more}}


def stage(pool, todo, name, f) -> list[dict]:
    rows, t0 = [], time.time()
    todo = [todo[i] for i in np.random.default_rng(0).permutation(len(todo))]
    for n, job in enumerate(as_completed([pool.submit(one, t) for t in todo]), 1):
        try:
            x = job.result()
        except BaseException:
            pool.shutdown(wait=False, cancel_futures=True)
            raise
        rows.append(x)
        f.write(json.dumps(x) + "\n")
        f.flush()
        if n % 40 == 0:
            print(f"{name}: {n}/{len(todo)}, {(time.time() - t0) / 60:.1f} min", flush=True)
    return sorted(rows, key=lambda x: (x["group"], x["place"], x["b"]))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=28)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=False)
    v, rows, done = {}, [], []
    with ProcessPoolExecutor(a.workers) as pool, (a.out / "rows.jsonl").open("w") as f:
        for step in STEPS:
            kind, world, _ = step
            fresh = stage(pool, tasks(*step), f"{kind} {world}", f)
            if kind == "lasts":
                v[kind] = judge_lasts(fresh)
            else:
                rows += fresh
                done.append(world)
                v[kind] = {"worlds": list(done), **judge_gifts(rows, done)}
            v["passed"] = v[kind]["passed"] and step == STEPS[-1]
            (a.out / "verdict.json").write_text(json.dumps(v, indent=1))
            if not v[kind]["passed"]:
                break
    print("SCREEN", "PASSED" if v["passed"] else f"NOT PASSED after {kind} {world}", flush=True)


if __name__ == "__main__":
    main()
