"""The registered screen (PREREG.md): is a gift worth more between a hunter and a gatherer, and enough to repay its cost?

    .conda/bin/python -m predpreygrass.evolutionary.discrete_space.specialist_exchange.screen --out <dir> [--workers 28]
"""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from predpreygrass.evolutionary.discrete_space.direct_reciprocity_two_foods.screen import boot, draw, returns
from predpreygrass.evolutionary.discrete_space.specialist_exchange import world as w

# ---- registered settings (PREREG.md) ----
SEED = 20_261_216
SIDE, AREA = 200, 4
GAPS = {"specialists": 0.475, "equal": 0.0}  # around a mean chance of 0.5
PLACES = ("near", "random")
WORLDS = ("always", "never")  # in this order: the marks of "always" decide halfway whether to go on
LAST_RUNS, LAST_STEPS, LAST_BLOCKS, LAST_FROM, MIN_N, MEAN_N = 20, 20_000, 10, 2, 50, 150
BURNIN, LOG_STEPS, LOG_ROOM = 4_000, 6_000, 1_600_000
POPS, GIFTS, GAP, FOLLOW, COMPLETE = 100, 400, 20, 4_000, 0.95
KINDS = ("lasts", "gifts")


def par(skills, place, **k) -> w.Par:
    return w.Par(arrive=4.0, fruits=3_200, grasses=6_400, size=SIDE, local=place == "near", kinds=True, gap=GAPS[skills], **k)


def new(seed, p, gene=w.NEVER) -> dict:
    return w.new(seed, p, gene, n=AREA * 150, q=AREA * 1000)


def lasts(skills, place, _, r, **k) -> dict:
    """Without giving."""
    p = par(skills, place, **k)
    st = new(draw(r), p)
    o = w.run(st, LAST_STEPS, draw(r), p, blocks=LAST_BLOCKS)["out"][LAST_FROM:]
    here = max(o[:, 0].sum(), 1)
    return {"min": float(o[:, 12].min()) if st["n"] else 0.0, "mean": float(o[:, 0].mean() * LAST_BLOCKS / LAST_STEPS),
            "no_meat": float(o[:, 19].sum()), "no_fruit": float(o[:, 20].sum()), "own_spare": float(o[:, 26].sum() / here),
            "other_spare": float(o[:, 27].sum() / here)}


def gifts(skills, place, world, r, follow=None, **k) -> dict:
    """The same request granted and refused; births of both counted until both are dead."""
    p = par(skills, place, **k)
    st = new(draw(r), p, {"never": w.NEVER, "always": w.ALWAYS}[world])
    w.run(st, BURNIN, draw(r), p)
    o = w.run(st, LOG_STEPS, draw(r), p, log=LOG_ROOM)
    if len(o["log"]) == LOG_ROOM:
        raise RuntimeError("request log full")
    s = o["out"][0]
    out = {**returns(o["log"], st["now"]), "asked": float(s[1]), "deaths": float(s[5]), "kin": int(o["log"][:, 5].sum()), "n": float(s[0] / LOG_STEPS),
           "caught": float(s[16]), "picked": float(s[17]), "births": float(s[4]), "pairs": 0, "b": 0.0, "c": 0.0, "own": 0, "unfinished": 0}
    for _ in range(GIFTS):
        w.run(st, GAP, draw(r), p)
        for _ in range(200):
            if not st["n"]:
                return out
            seed, trial = draw(r), w.copy(st)
            log = w.run(trial, 1, seed, p, log=1_000)["log"]
            if len(log):
                break
            st = trial
        else:
            return out
        t = log[int(r.integers(len(log)))]
        giver = int(np.flatnonzero(st["pi"][: st["n"], 0] == t[1])[0])
        out["own"] += int(st["pi"][giver, 12] == t[4])  # the giver is asked for the food it is good at
        born = []
        for grant in (1, 0):
            c = w.copy(st)
            o = w.run(c, follow or FOLLOW, seed, p, force=(t[1], t[2], grant), watch=(t[1], t[2]))
            born.append(o["born"])
            out["unfinished"] += o["steps"] == (follow or FOLLOW)
        out["pairs"] += 1
        out["c"] += float(born[1][0] - born[0][0])
        out["b"] += float(born[0][1] - born[1][1])
    return out


def one(task) -> dict:
    kind, skills, place, world, b = task
    r = np.random.default_rng([SEED, KINDS.index(kind), list(GAPS).index(skills), PLACES.index(place), WORLDS.index(world), b])
    return {"kind": kind, "skills": skills, "place": place, "world": world, "b": b, "r": {"lasts": lasts, "gifts": gifts}[kind](skills, place, world, r)}


def tasks(kind, world) -> list[tuple]:
    return [(kind, s, f, world, b) for s in GAPS for f in PLACES for b in range(LAST_RUNS if kind == "lasts" else POPS)]


# ---- judging
def cell(rows, n, **key) -> dict:
    c = [x["r"] for x in rows if all(x[k] == v for k, v in key.items())]
    if len(c) != n:
        raise ValueError("incomplete")
    return {k: np.array([x[k] for x in c], float) for k in c[0]}


def judge_lasts(rows) -> dict:
    out = {}
    for s in GAPS:
        for f in PLACES:
            v = cell(rows, LAST_RUNS, kind="lasts", skills=s, place=f)
            out[f"{s}/{f}"] = {"min": float(v["min"].min()), "mean": float(v["mean"].mean()), "own_spare": float(v["own_spare"].mean()),
                               "other_spare": float(v["other_spare"].mean()),
                               "starved_of_meat": float(v["no_meat"].sum() / max(v["no_meat"].sum() + v["no_fruit"].sum(), 1)),
                               "lasts": bool(v["min"].min() >= MIN_N and v["mean"].mean() >= MEAN_N)}
    return {"cells": out, "passed": all(d["lasts"] for d in out.values())}


def worth(b, c, n, q, t):
    """w x B - C per gift."""
    return (q / np.maximum(t, 1) * b - c) / np.maximum(n, 1)


def versus(x, y, f, seed=0) -> tuple[float, float]:
    """One-sided 95% limits of f(x) - f(y); populations of each arm resampled apart."""
    r, v = np.random.default_rng(seed), []
    for a in (x, y):
        a = np.array(a, float)
        v.append(f(*a[:, r.integers(0, a.shape[1], (10_000, a.shape[1]))].sum(2)))
    return float(np.quantile(v[0] - v[1], 0.05)), float(np.quantile(v[0] - v[1], 0.95))


def judge_gifts(rows, worlds=WORLDS) -> dict:
    out, more = {}, {}
    for a in worlds:
        for f in PLACES:
            cols = {}
            for s in GAPS:
                v = cell(rows, POPS, kind="gifts", skills=s, place=f, world=a)
                cols[s] = [v[k] for k in ("b", "c", "pairs", "returned", "turns")]
                t = {k: float(x.sum()) for k, x in v.items()}
                pairs = max(t["pairs"], 1)
                d = {"B": t["b"] / pairs, "C": t["c"] / pairs, "ratio": t["b"] / t["c"] if t["c"] > 0 else None, "w": t["returned"] / max(t["turns"], 1),
                     "per_life": t["asked"] / max(t["deaths"], 1), "kin": t["kin"] / max(t["asked"], 1), "own": t["own"] / pairs, "n": float(v["n"].mean()),
                     "caught": float(v["caught"].mean()), "picked": float(v["picked"].mean()), "births": float(v["births"].mean()),
                     "unfinished": t["unfinished"] / (2 * pairs), "pairs": int(pairs),
                     "C_limits": boot(v["c"], v["pairs"], f=lambda c, n: c / np.maximum(n, 1)), "wB_minus_C": boot(*cols[s], f=worth)}
                d["marks"] = {"costly": d["C_limits"][0] > 0, "enough populations complete": bool((v["pairs"] == GIFTS).mean() >= COMPLETE)}
                if a == "always":
                    d["marks"]["repaid"] = d["wB_minus_C"][0] > 0
                out[f"{s}/{f}/{a}"] = d
            more[f"{f}/{a}"] = {"B - C": versus(cols["specialists"], cols["equal"], lambda b, c, n, q, t: (b - c) / np.maximum(n, 1)),
                                "wB - C": versus(cols["specialists"], cols["equal"], worth)}
    return {"cells": out, "specialists_minus_equal": more, "passed": all(all(d["marks"].values()) for k, d in out.items() if k.startswith("specialists")),
            "better_than_equal": all(more[f"{f}/always"]["wB - C"][0] > 0 and
                                     all(out[f"{s}/{f}/always"]["marks"]["enough populations complete"] for s in GAPS) for f in PLACES)}


def stage(pool, kind, world, f) -> list[dict]:
    todo, rows, t0 = tasks(kind, world), [], time.time()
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
            print(f"{kind} {world}: {n}/{len(todo)}, {(time.time() - t0) / 60:.1f} min", flush=True)
    return sorted(rows, key=lambda x: (x["skills"], x["place"], x["b"]))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=28)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=False)
    v, rows, done = {}, [], []
    with ProcessPoolExecutor(a.workers) as pool, (a.out / "rows.jsonl").open("w") as f:
        for kind, world in (("lasts", "never"), ("gifts", "always"), ("gifts", "never")):
            new_rows = stage(pool, kind, world, f)
            if kind == "lasts":
                v["lasts"] = judge_lasts(new_rows)
            else:
                rows += new_rows
                done.append(world)
                v["gifts"] = {"worlds": list(done), **judge_gifts(rows, done)}
            v["passed"] = v[kind]["passed"] and len(done) == len(WORLDS)
            (a.out / "verdict.json").write_text(json.dumps(v, indent=1))
            if not v[kind]["passed"]:
                break
    print("SCREEN", "PASSED" if v["passed"] else f"NOT PASSED after {kind} {world}", flush=True)


if __name__ == "__main__":
    main()
