"""The registered screen, second registration (PREREG2.md: grid of 200 x 200; the first, PREREG.md, ran at commit 425236e6): 1 does the world last without giving, 2 is a gift worth it, 3 does giving last and spread.

    .conda/bin/python -m predpreygrass.evolutionary.discrete_space.direct_reciprocity_two_foods.screen --out <dir> [--workers 28]
"""

from __future__ import annotations

import argparse
import itertools
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from predpreygrass.evolutionary.discrete_space.direct_reciprocity_two_foods import world as w

# ---- registered settings (PREREG.md) ----
SEED = 20_261_214
SIDE = 200
AREA = (SIDE // w.SIZE) ** 2  # times the area of the first registration; food, prey and founders grow with it
PLACES = ("near", "random")
# stage 1
GRID = tuple(itertools.product((0.9, 0.95), (1.0, 2.0, 4.0), (800, 1200)))  # alert; arrive and fruits per 100 x 100 cells
S1_RUNS, S1_STEPS, S1_BLOCKS, S1_FROM = 20, 20_000, 10, 2
MIN_N, MEAN_N, MIN_FOOD = 50, 150, 0.2
# stage 2
BURNIN, LOG_STEPS, LOG_TAIL = 4_000, 6_000, 1_000
LOG_ROOM = AREA * 400_000  # requests
S2_POPS, GIFTS, GAP, FOLLOW = 100, 400, 20, 1_500
RATIO = 3.0
COMPLETE = 0.95  # populations that must yield all their requests
# stage 3
HALF, TAKER, HOARDER = (0.5, 0.5, 0.5, 5.0, 0.0), (1.0, 0.0, 0.0, 5.0, 0.0), (1.0, 1.0, 0.0, 9.0, 0.0)
MARKED, INV_STEPS, INV_POPS = 0.1, 3_000, 400
# name, residents, marked 10%, control
INVASIONS = (("neutral", w.RECIP, w.RECIP, False), ("never", w.RECIP, w.NEVER, False), ("half", w.RECIP, HALF, False),
             ("taker", w.RECIP, TAKER, False), ("hoarder", w.RECIP, HOARDER, False), ("always", w.RECIP, w.ALWAYS, False),
             ("neutral_control", w.RECIP, w.RECIP, True), ("never_control", w.RECIP, w.NEVER, True),
             ("neutral_rare", w.NEVER, w.NEVER, False), ("recip_rare", w.NEVER, w.RECIP, False))
MU, RUNS, RUN_STEPS, CHUNKS = 0.02, 20, 1_000_000, 20
# name, start, control, taste for meat or fruit evolves
LONG = (("from_giving", w.RECIP, False, False), ("from_giving_control", w.RECIP, True, False), ("from_never", w.NEVER, False, False),
        ("from_never_control", w.NEVER, True, False), ("from_giving_taste", w.RECIP, False, True))
HIGH, LOW, NEED = 0.60, 0.40, 16
MAX_DEAD = 0.01  # of the populations of an invasion or group arm
GROUPS, GROUP_POPS, GROUP_STEPS = (("give", w.RECIP), ("never", w.NEVER)), 100, 10_000
N_BOOT = 10_000


def draw(r) -> int:
    return int(r.integers(0, 2**32 - 1))


def par(setting, place, **k) -> w.Par:
    return w.Par(alert=setting[0], arrive=AREA * setting[1], fruits=AREA * setting[2], grasses=AREA * 1600, size=SIDE, local=place == "near", **k)


def new(seed, p, gene=w.NEVER) -> dict:
    return w.new(seed, p, gene, n=AREA * 150, q=AREA * 1000)


# ---- tasks: each returns plain numbers
def viable(setting, place, r) -> dict:
    p = par(setting, place)
    st = new(draw(r), p)
    o = w.run(st, S1_STEPS, draw(r), p, blocks=S1_BLOCKS)["out"][S1_FROM:]
    n = S1_STEPS / S1_BLOCKS
    return {"min": float(o[:, 12].min()) if st["n"] else 0.0, "mean": float(o[:, 0].mean() / n), "prey": float(o[:, 6].mean() / n),
            "no_meat": float(o[:, 19].sum()), "no_fruit": float(o[:, 20].sum()), "swap": float(o[:, 13].sum() / max(o[:, 0].sum(), 1))}


def returns(log, end) -> dict:
    """Of the requests i made to b (until LOG_TAIL before the end): share after which b later asks i."""
    last = {}
    for t, d, a, *_ in log.tolist():
        last[d, a] = t
    early = [(t, d, a) for t, d, a, *_ in log.tolist() if t < end - LOG_TAIL]
    return {"turns": len(early), "returned": sum(last.get((a, d), -1) > t for t, d, a in early)}


def gifts(setting, place, kind, r, **k) -> dict:
    """In a world where nobody / everybody gives: the same request granted and refused, births of both counted until both are dead."""
    p = par(setting, place, **k)
    st = new(draw(r), p, {"never": w.NEVER, "always": w.ALWAYS}[kind])
    w.run(st, BURNIN, draw(r), p)
    o = w.run(st, LOG_STEPS, draw(r), p, log=LOG_ROOM)
    if len(o["log"]) == LOG_ROOM:
        raise RuntimeError("request log full")
    out = {**returns(o["log"], st["now"]), "asked": float(o["out"][0, 1]), "deaths": float(o["out"][0, 5]), "kin": int(o["log"][:, 5].sum()),
           "n": float(o["out"][0, 0] / LOG_STEPS), "set_out": float(o["out"][0, 22]), "arrived": float(o["out"][0, 23]),
           "withdrawn": float(o["out"][0, 24]), "afar": float(o["out"][0, 25]), "pairs": 0, "b": 0.0, "c": 0.0, "meat": 0, "unfinished": 0}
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
        born = []
        for grant in (1, 0):
            c = w.copy(st)
            o = w.run(c, FOLLOW, seed, p, force=(t[1], t[2], grant), watch=(t[1], t[2]))
            born.append(o["born"])
            out["unfinished"] += o["steps"] == FOLLOW
        out["pairs"] += 1
        out["meat"] += int(t[4] == 0)
        out["c"] += float(born[1][0] - born[0][0])
        out["b"] += float(born[0][1] - born[1][1])
    return out


def invade(setting, place, arm, r) -> dict:
    """A tenth of a settled population is marked and gets the invader's traits; change of its share after INV_STEPS."""
    _, resident, invader, control = arm
    p = par(setting, place, shuffled=control)
    st = new(draw(r), p, resident)
    w.run(st, BURNIN, draw(r), p)
    if st["n"] < 10:
        return {"alive": 0, "change": 0.0}
    pick = r.choice(st["n"], round(MARKED * st["n"]), replace=False)
    st["pi"][pick, 7], st["gene"][pick] = 1, invader
    before = len(pick) / st["n"]
    w.run(st, INV_STEPS, draw(r), p)
    n = st["n"]
    return {"alive": n, "change": float(st["pi"][:n, 7].mean() - before) if n else 0.0}


def evolve(setting, place, arm, r) -> dict:
    """All traits of giving mutate at every birth."""
    _, start, control, taste = arm
    p = par(setting, place, shuffled=control, mu=MU, mu_bias=MU if taste else 0.0)
    st = new(draw(r), p, start)
    o = w.run(st, RUN_STEPS, draw(r), p, blocks=CHUNKS)["out"]
    n, ids = st["n"], {int(i): k for k, i in enumerate(st["pi"][: st["n"], 0])}
    bias = st["gene"][:n, w.BIAS]
    pairs = [(float(bias[k]), float(bias[ids[int(q)]])) for k, q in enumerate(st["pi"][:n, 8]) if int(q) in ids and ids[int(q)] > k]
    return {"alive": n, "asked": o[:, 1].tolist(), "made": o[:, 2].tolist(), "n": o[:, 0].tolist(), "births": o[:, 4].tolist(),
            "traits": (o[:, 7:12] / np.maximum(o[:, :1], 1)).tolist(), "bias": bias.tolist() if taste else [], "bias_pairs": pairs if taste else []}


def group(setting, place, arm, r) -> dict:
    p = par(setting, place)
    st = new(draw(r), p, arm[1])
    w.run(st, BURNIN, draw(r), p)
    o = w.run(st, GROUP_STEPS, draw(r), p)
    return {"alive": st["n"], "n": float(o["out"][0, 0] / GROUP_STEPS), "life": float(o["lives"][1] / max(o["lives"][0], 1))}


KINDS = {"viable": viable, "gifts": gifts, "invade": invade, "evolve": evolve, "group": group}


def one(task) -> dict:
    kind, setting, place, arm, b = task
    names = {"viable": [None], "gifts": ["never", "always"], "invade": [a[0] for a in INVASIONS], "evolve": [a[0] for a in LONG],
             "group": [a[0] for a in GROUPS]}[kind]
    arms = {"gifts": ["never", "always"], "invade": INVASIONS, "evolve": LONG, "group": GROUPS}.get(kind)
    k = names.index(arm)
    r = np.random.default_rng([SEED, list(KINDS).index(kind), GRID.index(tuple(setting)), PLACES.index(place), k, b])
    args = (setting, place, r) if arms is None else (setting, place, arms[k], r)
    return {"kind": kind, "setting": list(setting), "place": place, "arm": arm, "b": b, "r": KINDS[kind](*args)}


def tasks(stage, setting=None) -> list[tuple]:
    if stage == 1:
        return [("viable", g, f, None, b) for g in GRID for f in PLACES for b in range(S1_RUNS)]
    if stage == 2:
        return [("gifts", setting, f, a, b) for f in PLACES for a in ("never", "always") for b in range(S2_POPS)]
    return [(k, setting, f, a[0], b) for k, arms, reps in (("evolve", LONG, RUNS), ("invade", INVASIONS, INV_POPS), ("group", GROUPS, GROUP_POPS))
            for f in PLACES for a in arms for b in range(reps)]


# ---- judging
def judge1(rows) -> dict:
    """Settings in which all runs last, in both placements; of these the one with the most even shortage of the two foods."""
    cells = []
    for g in GRID:
        c = {f: [x["r"] for x in rows if tuple(x["setting"]) == g and x["place"] == f] for f in PLACES}
        if any(len(v) != S1_RUNS for v in c.values()):
            raise ValueError("incomplete")
        both = [x for v in c.values() for x in v]
        dead = sum(x["no_meat"] + x["no_fruit"] for x in both)
        even = min(sum(x["no_meat"] for x in both), sum(x["no_fruit"] for x in both)) / max(dead, 1)
        lasts = all(x["min"] >= MIN_N for x in both) and all(np.mean([x["mean"] for x in v]) >= MEAN_N for v in c.values())
        cells.append({"setting": list(g), "lasts": bool(lasts), "even": float(even), "min": min(x["min"] for x in both),
                      "mean": float(np.mean([x["mean"] for x in both])), "swap": float(np.mean([x["swap"] for x in both]))})
    good = [c for c in cells if c["lasts"] and c["even"] >= MIN_FOOD]
    return {"cells": cells, "passed": bool(good), "setting": max(good, key=lambda c: c["even"])["setting"] if good else None}


def boot(*cols, f, seed=0, q=0.05):
    """One-sided limits (95% by default: 5th and 95th percentile) of f(sums of the columns) over resampled populations."""
    a = np.array(cols, float)
    pick = np.random.default_rng(seed).integers(0, a.shape[1], (N_BOOT, a.shape[1]))
    v = f(*a[:, pick].sum(2))
    return float(np.quantile(v, q)), float(np.quantile(v, 1 - q))


def judge2(rows) -> dict:
    out = {}
    for f in PLACES:
        for a in ("never", "always"):
            c = [x["r"] for x in rows if x["place"] == f and x["arm"] == a]
            if len(c) != S2_POPS:
                raise ValueError("incomplete")
            col = {k: np.array([x[k] for x in c], float) for k in c[0]}
            pairs = max(col["pairs"].sum(), 1)
            d = {"B": float(col["b"].sum() / pairs), "C": float(col["c"].sum() / pairs), "pairs": int(pairs),
                 "returned": float(col["returned"].sum() / max(col["turns"].sum(), 1)), "per_life": float(col["asked"].sum() / max(col["deaths"].sum(), 1)),
                 "kin": float(col["kin"].sum() / max(col["asked"].sum(), 1)), "meat": float(col["meat"].sum() / pairs),
                 "unfinished": float(col["unfinished"].sum() / (2 * pairs)), "n": float(col["n"].mean())}
            d["C_low"] = boot(col["c"], col["pairs"], f=lambda c, n: c / np.maximum(n, 1))[0]
            d["B_minus_3C"] = boot(col["b"], col["c"], col["pairs"], f=lambda b, c, n: (b - RATIO * c) / np.maximum(n, 1))
            d["wB_minus_C"] = boot(col["b"], col["c"], col["pairs"], col["returned"], col["turns"],
                                   f=lambda b, c, n, q, t: (q / np.maximum(t, 1) * b - c) / np.maximum(n, 1))
            d["bars"] = {"costly": d["C_low"] > 0, "worth three times its cost": d["B_minus_3C"][0] > 0,
                         "enough populations complete": bool((col["pairs"] == GIFTS).mean() >= COMPLETE)}
            if a == "always":  # how often a favour can be returned, where favours are done
                d["bars"]["returned often enough"] = d["wB_minus_C"][0] > 0
            out[f"{f}/{a}"] = d
    return {"cells": out, "passed": all(v for d in out.values() for v in d["bars"].values())}


def lasting(rows) -> int:
    """Runs in which at least HIGH of the requests is granted in 9 of the 10 last chunks, the last one included."""
    k = 0
    for x in rows:
        if x["alive"]:
            s = np.array(x["made"]) / np.maximum(x["asked"], 1)
            s = s[CHUNKS // 2 :]
            k += (s >= HIGH).sum() >= 9 and s[-1] >= HIGH
    return int(k)


def given(x) -> float:
    """Share granted over the second half; NaN if the population died out."""
    h = CHUNKS // 2
    return sum(x["made"][h:]) / max(sum(x["asked"][h:]), 1) if x["alive"] else float("nan")


def versus(a, b, seed=0) -> tuple[float, float]:
    """One-sided 95% limits of mean(a) - mean(b), populations resampled."""
    r = np.random.default_rng(seed)
    a, b = np.array(a), np.array(b)
    d = a[r.integers(0, len(a), (N_BOOT, len(a)))].mean(1) - b[r.integers(0, len(b), (N_BOOT, len(b)))].mean(1)
    return float(np.quantile(d, 0.05)), float(np.quantile(d, 0.95))


def judge3(rows) -> dict:
    cell: dict = {}
    for x in rows:
        cell.setdefault((x["kind"], x["place"], x["arm"]), []).append(x["r"])
    for kind, arms, reps in (("invade", INVASIONS, INV_POPS), ("evolve", LONG, RUNS), ("group", GROUPS, GROUP_POPS)):
        if any(len(cell.get((kind, f, a[0]), [])) != reps for f in PLACES for a in arms):
            raise ValueError("incomplete")
    out = {}
    for f in PLACES:
        ch = {a[0]: [x["change"] for x in cell["invade", f, a[0]]] for a in INVASIONS}
        v = {a: versus(ch[a], ch["neutral"]) for a in ("never", "half", "taker", "hoarder", "always")}
        v["never_control"] = versus(ch["never_control"], ch["neutral_control"])
        v["recip_rare"] = versus(ch["recip_rare"], ch["neutral_rare"])
        share = {a[0]: [given(x) for x in cell["evolve", f, a[0]]] for a in LONG}
        n = {a: [x["n"] for x in cell["group", f, a]] for a in ("give", "never")}
        kept, spread = (lasting(cell["evolve", f, a]) for a in ("from_giving", "from_never"))
        lost = sum(s <= LOW for s in share["from_giving_control"])
        dead = {"/".join(k): sum(not x["alive"] for x in c) for k, c in cell.items() if k[1] == f}
        level2 = {"populations last": all(dead[f"{k}/{f}/{a[0]}"] <= MAX_DEAD * reps for k, arms, reps in
                                          (("invade", INVASIONS, INV_POPS), ("group", GROUPS, GROUP_POPS)) for a in arms),
                  **{f"{a} kept down": v[a][1] < 0 for a in ("never", "half", "taker", "hoarder")},
                  "control: never-givers gain": v["never_control"][0] > 0, "giving lasts with mutation": kept >= NEED,
                  "control: giving lost with mutation": lost >= NEED, "more predators when all give": versus(n["give"], n["never"])[0] > 0}
        spreads = {"givers at 10% gain": v["recip_rare"][0] > 0, "giving spreads with mutation": spread >= NEED}
        taste = [np.array(x["bias"]) for x in cell["evolve", f, "from_giving_taste"]]
        pairs = [np.array(x["bias_pairs"]) for x in cell["evolve", f, "from_giving_taste"]]
        out[f] = {"level2": level2, "spread": spreads, "level2_met": all(level2.values()), "spread_met": all(level2.values()) and all(spreads.values()),
                  "against_neutral": v, "mean_change": {k: float(np.mean(c)) for k, c in ch.items()}, "granted": share,
                  "runs": {"kept": kept, "lost_control": lost, "spread": spread}, "predators": {k: float(np.mean(x)) for k, x in n.items()},
                  "died_out": dead,
                  "traits_last": {a[0]: np.mean([x["traits"][-1] for x in cell["evolve", f, a[0]]], 0).round(3).tolist() for a in LONG},
                  "taste_sd": [float(t.std()) if len(t) else None for t in taste],
                  "taste_partners_r": [float(np.corrcoef(q.T)[0, 1]) if len(q) > 5 and q.std(0).min() > 0 else None for q in pairs]}
    return {"places": out, "passed": all(o["level2_met"] for o in out.values()), "spread": all(o["spread_met"] for o in out.values())}


def stage(pool, k, setting, out) -> dict:
    todo, rows, t0 = tasks(k, setting), [], time.time()
    if k < 3:
        todo = [todo[i] for i in np.random.default_rng(k).permutation(len(todo))]
    with (out / f"stage{k}.jsonl").open("w") as f:
        for n, job in enumerate(as_completed([pool.submit(one, t) for t in todo]), 1):
            try:
                x = job.result()
            except BaseException:
                pool.shutdown(wait=False, cancel_futures=True)  # no further tasks after a failure
                raise
            rows.append(x)
            f.write(json.dumps(x) + "\n")
            f.flush()
            if n % max(len(todo) // 20, 1) == 0:
                print(f"stage {k}: {n}/{len(todo)}, {(time.time() - t0) / 60:.1f} min", flush=True)
    rows.sort(key=lambda x: (x["kind"], x["setting"], x["place"], str(x["arm"]), x["b"]))  # the verdict does not depend on who finished first
    v = {1: judge1, 2: judge2, 3: judge3}[k](rows)
    (out / f"verdict{k}.json").write_text(json.dumps(v, indent=1))
    print(f"stage {k}:", "PASSED" if v["passed"] else "NOT PASSED", flush=True)
    return v


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=28)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=False)
    with ProcessPoolExecutor(a.workers) as pool:
        v = stage(pool, 1, None, a.out)
        if v["passed"]:
            setting = tuple(v["setting"])
            print("setting", setting, flush=True)
            v = stage(pool, 2, setting, a.out)
            if v["passed"]:
                v = stage(pool, 3, setting, a.out)
                print("spread:", "met" if v["spread"] else "not met", flush=True)
    print("SCREEN", "PASSED" if v["passed"] else "NOT PASSED", flush=True)


if __name__ == "__main__":
    main()
