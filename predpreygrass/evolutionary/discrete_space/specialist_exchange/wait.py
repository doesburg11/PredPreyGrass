"""Second registration (PREREG2.md): hunters and gatherers that must wait after a birth. Is a gift then worth enough to repay its cost?

    .conda/bin/python -m predpreygrass.evolutionary.discrete_space.specialist_exchange.wait --out <dir> [--workers 28]
"""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from predpreygrass.evolutionary.discrete_space.direct_reciprocity_two_foods.screen import boot
from predpreygrass.evolutionary.discrete_space.specialist_exchange import screen as s

# ---- registered settings (PREREG2.md) ----
SEED = 20_261_217
RESTS = {"wait": 200, "none": 0}  # steps after a birth before the parent can breed again
POPS = {"wait": 200, "none": 100}
FOLLOW = 8_000
STEPS = (("lasts", "never", ("wait", "none")), ("gifts", "always", ("wait", "none")), ("gifts", "never", ("wait",)))


def count(kind, rest) -> int:
    return s.LAST_RUNS if kind == "lasts" else POPS[rest]


def tasks(kind, world, rests) -> list[tuple]:
    return [(kind, rest, f, world, b) for rest in rests for f in s.PLACES for b in range(count(kind, rest))]


def one(task) -> dict:
    kind, rest, place, world, b = task
    r = np.random.default_rng([SEED, s.KINDS.index(kind), list(RESTS).index(rest), s.PLACES.index(place), s.WORLDS.index(world), b])
    k = {"rest": RESTS[rest]} | ({"follow": FOLLOW} if kind == "gifts" else {})
    return {"kind": kind, "rest": rest, "place": place, "world": world, "b": b, "r": getattr(s, kind)("specialists", place, world, r, **k)}


def judge_lasts(rows) -> dict:
    out = {}
    for rest in RESTS:
        for f in s.PLACES:
            v = s.cell(rows, s.LAST_RUNS, kind="lasts", rest=rest, place=f)
            out[f"{rest}/{f}"] = {"min": float(v["min"].min()), "mean": float(v["mean"].mean()), "own_spare": float(v["own_spare"].mean()),
                                  "other_spare": float(v["other_spare"].mean()),
                                  "lasts": bool(v["min"].min() >= s.MIN_N and v["mean"].mean() >= s.MEAN_N)}
    return {"cells": out, "passed": all(d["lasts"] for d in out.values())}


def judge_gifts(rows, worlds) -> dict:
    out, cols = {}, {}
    for a in worlds:
        for rest in RESTS if a == "always" else ("wait",):
            for f in s.PLACES:
                v = s.cell(rows, POPS[rest], kind="gifts", rest=rest, place=f, world=a)
                cols[rest, f, a] = c = [v[k] for k in ("b", "c", "pairs", "returned", "turns")]
                t = {k: float(x.sum()) for k, x in v.items()}
                pairs = max(t["pairs"], 1)
                d = {"B": t["b"] / pairs, "C": t["c"] / pairs, "ratio": t["b"] / t["c"] if t["c"] > 0 else None, "w": t["returned"] / max(t["turns"], 1),
                     "per_life": t["asked"] / max(t["deaths"], 1), "kin": t["kin"] / max(t["asked"], 1), "own": t["own"] / pairs, "n": float(v["n"].mean()),
                     "caught": float(v["caught"].mean()), "picked": float(v["picked"].mean()), "births": float(v["births"].mean()),
                     "unfinished": t["unfinished"] / (2 * pairs), "pairs": int(pairs),
                     "B_limits": boot(v["b"], v["pairs"], f=lambda b, n: b / np.maximum(n, 1)),
                     "C_limits": boot(v["c"], v["pairs"], f=lambda b, n: b / np.maximum(n, 1)), "wB_minus_C": boot(*c, f=s.worth)}
                d["marks"] = {"costly": d["C_limits"][0] > 0, "enough populations complete": bool((v["pairs"] == s.GIFTS).mean() >= s.COMPLETE)}
                if a == "always":
                    d["marks"]["repaid"] = d["wB_minus_C"][0] > 0
                out[f"{rest}/{f}/{a}"] = d
    more = {f: {"B": s.versus(cols["wait", f, "always"], cols["none", f, "always"], lambda b, c, n, q, t: b / np.maximum(n, 1)),
                "C": s.versus(cols["wait", f, "always"], cols["none", f, "always"], lambda b, c, n, q, t: c / np.maximum(n, 1)),
                "wB - C": s.versus(cols["wait", f, "always"], cols["none", f, "always"], s.worth)} for f in s.PLACES}
    full = all(out[f"{rest}/{f}/always"]["marks"]["enough populations complete"] for rest in RESTS for f in s.PLACES)
    return {"cells": out, "wait_minus_none": more, "passed": all(all(d["marks"].values()) for k, d in out.items() if k.startswith("wait/")),
            "better_than_none": full and all(m["wB - C"][0] > 0 for m in more.values())}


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
    return sorted(rows, key=lambda x: (x["rest"], x["place"], x["b"]))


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
            new = stage(pool, tasks(*step), f"{kind} {world}", f)
            if kind == "lasts":
                v[kind] = judge_lasts(new)
            else:
                rows += new
                done.append(world)
                v[kind] = {"worlds": list(done), **judge_gifts(rows, done)}
            v["passed"] = v[kind]["passed"] and step == STEPS[-1]
            (a.out / "verdict.json").write_text(json.dumps(v, indent=1))
            if not v[kind]["passed"]:
                break
    print("SCREEN", "PASSED" if v["passed"] else f"NOT PASSED after {kind} {world}", flush=True)


if __name__ == "__main__":
    main()
