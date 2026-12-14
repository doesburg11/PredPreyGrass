"""Third registration (PREREG3.md): a call for help that the partner hears from afar. What is answering it worth, and how often do favours come back?

    .conda/bin/python -m predpreygrass.evolutionary.discrete_space.direct_reciprocity_two_foods.call --out <dir> [--workers 28]
"""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from predpreygrass.evolutionary.discrete_space.direct_reciprocity_two_foods import screen as s

SEED = 20_261_215
SETTING = (0.95, 1.0, 800)  # chosen by stage 1 of the second registration
HEAR = 15
LIMITS = {"today": {"short": 3.0, "spare": 5.0}, "surplus": {"short": 6.0, "spare": 8.0}}  # asks below, gives from
WORLDS = ("always", "never")  # in this order: the marks of "always" decide halfway whether to go on
Q = 0.025  # one-sided 97.5% limits, because either of two sets of limits can pass


def tasks(worlds=WORLDS) -> list[tuple]:
    return [(m, f, a, b) for a in worlds for m in LIMITS for f in s.PLACES for b in range(s.S2_POPS)]


def one(task) -> dict:
    m, f, a, b = task
    r = np.random.default_rng([SEED, list(LIMITS).index(m), s.PLACES.index(f), WORLDS.index(a), b])
    return {"limits": m, "place": f, "arm": a, "b": b, "r": s.gifts(SETTING, f, a, r, hear=HEAR, **LIMITS[m])}


def judge(rows, worlds=WORLDS) -> dict:
    out = {}
    for m in LIMITS:
        for f in s.PLACES:
            for a in worlds:
                c = [x["r"] for x in rows if (x["limits"], x["place"], x["arm"]) == (m, f, a)]
                if len(c) != s.S2_POPS:
                    raise ValueError("incomplete")
                v = {k: np.array([x[k] for x in c], float) for k in c[0]}
                t = {k: x.sum() for k, x in v.items()}
                pairs, asked = max(t["pairs"], 1), max(t["asked"], 1)
                d = {"B": t["b"] / pairs, "C": t["c"] / pairs, "ratio": t["b"] / t["c"] if t["c"] > 0 else None, "returned": t["returned"] / max(t["turns"], 1),
                     "per_life": t["asked"] / max(t["deaths"], 1), "kin": t["kin"] / asked, "meat": t["meat"] / pairs, "n": v["n"].mean(),
                     "from_afar": t["afar"] / asked, "arrived": t["arrived"] / max(t["set_out"], 1), "withdrawn": t["withdrawn"] / max(t["set_out"], 1),
                     "unfinished": t["unfinished"] / (2 * pairs), "pairs": pairs}
                d = {k: None if x is None else float(x) for k, x in d.items()}
                d["C_limits"] = s.boot(v["c"], v["pairs"], f=lambda c, n: c / np.maximum(n, 1), q=Q)
                d["B_minus_3C"] = s.boot(v["b"], v["c"], v["pairs"], f=lambda b, c, n: (b - 3 * c) / np.maximum(n, 1), q=Q)
                d["wB_minus_C"] = s.boot(v["b"], v["c"], v["pairs"], v["returned"], v["turns"],
                                         f=lambda b, c, n, q, t: (q / np.maximum(t, 1) * b - c) / np.maximum(n, 1), q=Q)
                d["bars"] = {"costly": d["C_limits"][0] > 0, "enough populations complete": bool((v["pairs"] == s.GIFTS).mean() >= s.COMPLETE)}
                if a == "always":
                    d["bars"]["returned often enough"] = d["wB_minus_C"][0] > 0
                out[f"{m}/{f}/{a}"] = d
    sets = {m: all(all(d["bars"].values()) for k, d in out.items() if k.startswith(m + "/")) for m in LIMITS}
    return {"cells": out, "limits_passed": sets, "passed": any(sets.values())}


def stage(pool, world, f) -> list[dict]:
    todo, rows, t0 = tasks((world,)), [], time.time()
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
            print(f"{world}: {n}/{len(todo)}, {(time.time() - t0) / 60:.1f} min", flush=True)
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=28)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=False)
    rows, done = [], []
    with ProcessPoolExecutor(a.workers) as pool, (a.out / "rows.jsonl").open("w") as f:
        for world in WORLDS:
            rows += stage(pool, world, f)
            done.append(world)
            rows.sort(key=lambda x: (x["limits"], x["place"], x["arm"], x["b"]))
            v = {"worlds": list(done), **judge(rows, done)}
            (a.out / "verdict.json").write_text(json.dumps(v, indent=1))
            if not v["passed"]:
                break
    print("SCREEN", "PASSED" if v["passed"] else f"NOT PASSED after {done}", v["limits_passed"], flush=True)


if __name__ == "__main__":
    main()
