"""Third registration (PREREG3.md): equal predators that also wait after a birth, the comparison for the specialists of wait.py.

    .conda/bin/python -m predpreygrass.evolutionary.discrete_space.specialist_exchange.equal_wait --specialists <data/wait/rows.jsonl> --out <dir>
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
from predpreygrass.evolutionary.discrete_space.specialist_exchange import wait as v

SEED = 20_261_218
REST, POPS = v.RESTS["wait"], v.POPS["wait"]
COLS = ("b", "c", "pairs", "returned", "turns")


def tasks(kind) -> list[tuple]:
    return [(kind, f, b) for f in s.PLACES for b in range(s.LAST_RUNS if kind == "lasts" else POPS)]


def one(task) -> dict:
    kind, place, b = task
    r = np.random.default_rng([SEED, s.KINDS.index(kind), s.PLACES.index(place), b])
    k = {"rest": REST} | ({"follow": v.FOLLOW} if kind == "gifts" else {})
    return {"kind": kind, "place": place, "b": b, "r": getattr(s, kind)("equal", place, "never" if kind == "lasts" else "always", r, **k)}


def specialists(path) -> list[dict]:
    """The group with the wait, where everybody gives; raises if it is incomplete."""
    rows = [x for x in map(json.loads, Path(path).read_text().splitlines()) if (x["kind"], x["rest"], x["world"]) == ("gifts", "wait", "always")]
    for f in s.PLACES:
        s.cell(rows, POPS, place=f)
    return sorted(rows, key=lambda x: (x["place"], x["b"]))


def judge_lasts(rows) -> dict:
    out = {}
    for f in s.PLACES:
        c = s.cell(rows, s.LAST_RUNS, kind="lasts", place=f)
        out[f] = {"min": float(c["min"].min()), "mean": float(c["mean"].mean()), "own_spare": float(c["own_spare"].mean()), "other_spare": float(c["other_spare"].mean())}
        out[f]["lasts"] = out[f]["min"] >= s.MIN_N and out[f]["mean"] >= s.MEAN_N
    return {"cells": out, "passed": all(d["lasts"] for d in out.values())}


def judge(equal, special) -> dict:
    cells, more = {}, {}
    for f in s.PLACES:
        cols = {}
        for name, rows in (("specialists", special), ("equal", equal)):
            c = s.cell(rows, POPS, kind="gifts", place=f)
            cols[name] = k = [c[q] for q in COLS]
            t = {q: float(x.sum()) for q, x in c.items()}
            pairs = max(t["pairs"], 1)
            cells[f"{name}/{f}"] = {
                "B": t["b"] / pairs, "C": t["c"] / pairs, "ratio": t["b"] / t["c"] if t["c"] > 0 else None, "w": t["returned"] / max(t["turns"], 1),
                "per_life": t["asked"] / max(t["deaths"], 1), "n": float(c["n"].mean()), "unfinished": t["unfinished"] / (2 * pairs),
                "B_limits": boot(*k[:3], f=lambda b, c, n: b / np.maximum(n, 1)), "C_limits": boot(*k[:3], f=lambda b, c, n: c / np.maximum(n, 1)),
                "wB_minus_C": boot(*k, f=s.worth), "complete": bool((c["pairs"] == s.GIFTS).mean() >= s.COMPLETE)}
        more[f] = {"B": s.versus(cols["specialists"], cols["equal"], lambda b, c, n, q, t: b / np.maximum(n, 1)),
                   "C": s.versus(cols["specialists"], cols["equal"], lambda b, c, n, q, t: c / np.maximum(n, 1)),
                   "wB - C": s.versus(cols["specialists"], cols["equal"], s.worth)}
    return {"cells": cells, "specialists_minus_equal": more,
            "specialists_better": all(d["complete"] for d in cells.values()) and all(m["wB - C"][0] > 0 for m in more.values())}


def stage(pool, kind, f) -> list[dict]:
    todo, rows, t0 = tasks(kind), [], time.time()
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
            print(f"{kind}: {n}/{len(todo)}, {(time.time() - t0) / 60:.1f} min", flush=True)
    return sorted(rows, key=lambda x: (x["place"], x["b"]))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--specialists", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=28)
    a = ap.parse_args()
    special = specialists(a.specialists)  # stops here if the other run is incomplete
    a.out.mkdir(parents=True, exist_ok=False)
    out = {}
    with ProcessPoolExecutor(a.workers) as pool, (a.out / "rows.jsonl").open("w") as f:
        for kind in s.KINDS:
            rows = stage(pool, kind, f)
            out[kind] = judge_lasts(rows) if kind == "lasts" else judge(rows, special)
            (a.out / "verdict.json").write_text(json.dumps(out, indent=1))
            if kind == "lasts" and not out[kind]["passed"]:
                print("NO ANSWER: equal predators do not last", flush=True)
                return
    print("SPECIALISTS BETTER:", out["gifts"]["specialists_better"], flush=True)


if __name__ == "__main__":
    main()
