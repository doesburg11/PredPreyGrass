"""Second check: givers who help only predators in good standing, against non-givers and half-givers (PREREG_COMPETE.md).

The world is world.py, unchanged, run one step at a time without its own gifts; the gifts are added here.

    .conda/bin/python -m predpreygrass.evolutionary.continuous_space.rescue_gift_simulation.compete --out <dir> [--workers 28]
"""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from numba import njit

from predpreygrass.evolutionary.continuous_space.rescue_gift_simulation import world as w

# ---- registered settings (PREREG_COMPETE.md) ----
WAIT = 2 * int(w.CAL["T"])
RULE = w.Rule(4.0, 5.0, 17.0)
GIVER, NONE, ALWAYS, HALF = 0, 1, 2, 3  # types: helps those in good standing; never; everybody; as GIVER but half the time
ERROR = 0.05  # an intended gift fails
STANDING = ("personal", "family")  # a newborn starts in good standing, or with its parent's
INFO = ("true", "shuffled")
BURNIN, GAP, TRIAL_STEPS = 40_000, 5_000, 5_000_000
POPS, TRIALS = 100, 100
RUNS, RUN_STEPS, MU, CHUNKS = 40, 10_000_000, 0.01, 20
NEED_RUNS, LOW, HIGH, LASTS = 32, 0.25, 0.50, 0.9  # LASTS: share of the judged chunks that must be at most LOW
GROUP_STEPS = 500_000
ALPHA = 0.05 / len(STANDING)
N_BOOT = 10_000
SEED = 20_261_215
# single invaders: name, residents, invader, information
ARMS = (("neutral", GIVER, GIVER, "true"), ("none", GIVER, NONE, "true"), ("half", GIVER, HALF, "true"), ("always", GIVER, ALWAYS, "true"),
        ("neutral_shuffled", GIVER, GIVER, "shuffled"), ("none_shuffled", GIVER, NONE, "shuffled"),
        ("half_shuffled", GIVER, HALF, "shuffled"), ("neutral_rare", NONE, NONE, "true"), ("giver_rare", NONE, GIVER, "true"))
LONG = (("from_giving", GIVER, "true"), ("from_giving_shuffled", GIVER, "shuffled"), ("from_none", NONE, "true"))
GROUPS = (("all_give", GIVER), ("none_give", NONE))
EMPTY = np.zeros(0, np.int64)


@njit(cache=True)
def _steps(before, food_state, x, y, h, e, tau, ident, label, n, fx, fy, fg, nf, next_id, wait, steps, food, gift, rescue, keep, error, family,
           shuffled, mu, watch, chunks, empty, restore):
    """label = type + 4 x (bad standing) + 8 x mark. Changes the arrays in place. Returns, per chunk of steps, predator-steps per
    type; then falls below `rescue`, gifts asked, made, and refused because of the standing seen."""
    people = np.zeros((chunks, 4))
    falls = asked = made = refused = 0
    s = 0
    while s < steps:
        s += 1
        n, nf, next_id, _, old, _, _, _, _, _ = w._run(
            before, food_state, x, y, h, e, tau, ident, label, n, fx, fy, fg, nf, next_id, wait, 1, food, 0.0, -1.0, 1e9, False, 0.0, -1, -1,
            empty, False, 0)
        for i in range(old, n):  # newborns carry their parent's label
            t = label[i] % 4
            if mu > 0 and np.random.random() < mu:
                t = (t + 1 + np.random.randint(0, 3)) % 4
            bad = (label[i] // 4) % 2 if family else 0
            label[i] = t + 4 * bad + 8 * (label[i] // 8)
        for i in range(old):
            if not (before[i] >= rescue and e[i] < rescue):
                continue
            falls += 1
            b = w._giver(x, y, e, old, i, keep)
            if b < 0:
                continue
            asked += 1
            j = i
            if shuffled and old > 1:  # the standing seen is that of a random other predator
                j = np.random.randint(0, old - 1)
                j += j >= i
            good = (label[j] // 4) % 2 == 0
            t = label[b] % 4
            gives = t == 2 or (t != 1 and good and (t == 0 or np.random.random() < 0.5))
            refused += t != 1 and t != 2 and not good
            if gives and error > 0 and np.random.random() < error:
                gives = False
            if gives:
                e[b] -= gift
                e[i] = min(w.CAP, e[i] + gift)
                made += 1
            if restore and gives:  # repaired rule (PILOT_REPAIR.md): any gift made earns good standing
                label[b] = t + 8 * (label[b] // 8)
            elif good:  # only what is done to somebody seen in good standing counts
                label[b] = t + 4 * (not gives) + 8 * (label[b] // 8)
        c = (s - 1) * chunks // steps
        marks = 0
        for i in range(n):
            people[c, label[i] % 4] += 1
            marks += label[i] // 8
        if n == 0 or (watch and (marks == 0 or marks == n)):
            break
    return n, nf, next_id, s, people, np.array([falls, asked, made, refused])


def run(st, steps, seed, family, shuffled, mu=0.0, watch=False, chunks=1, error=ERROR, rule=RULE, food=w.FOOD, restore=False) -> dict:
    """Runs `st` in place."""
    w.seed_stream(seed)
    n, nf, nid, s, people, g = _steps(
        st["before"], np.array([seed], np.uint64), st["x"], st["y"], st["h"], st["e"], st["tau"], st["ident"], st["label"], st["n"], st["fx"],
        st["fy"], st["fg"], st["nf"], st["next_id"], WAIT, steps, food, *map(float, rule), error, family, shuffled, mu, watch, chunks, EMPTY, restore)
    st["n"], st["nf"], st["next_id"] = n, nf, nid
    return {"steps": s, "people": people, **dict(zip(("falls", "asked", "made", "refused"), g.tolist(), strict=True))}


def draw(r) -> int:
    return int(r.integers(0, 2**32 - 1))


def start(r, resident, family, shuffled) -> dict:
    st = w.new(draw(r))
    st["label"][: st["n"]] = resident
    run(st, BURNIN, draw(r), family, shuffled)
    return st


# ---- tasks ----
def single(arm, family, r) -> dict:
    """One predator of a resident population becomes the invader (keeping its standing); followed until its family is gone or everybody."""
    _, resident, invader, info = arm
    shuffled = info == "shuffled"
    st = start(r, resident, family, shuffled)
    out = {"fixed": 0, "lost": 0, "unresolved": 0, "extinct": 0, "asked": 0, "made": 0, "refused": 0}
    for _ in range(TRIALS):
        o = run(st, GAP, draw(r), family, shuffled)
        for k in ("asked", "made", "refused"):
            out[k] += o[k]
        if not st["n"]:
            break
        c = w.copy(st)
        i = int(r.integers(st["n"]))
        c["label"][i] = c["label"][i] // 4 * 4 + invader + 8
        run(c, TRIAL_STEPS, draw(r), family, shuffled, watch=True)
        marks = int((c["label"][: c["n"]] // 8).sum())
        out["extinct" if not c["n"] else "fixed" if marks == c["n"] else "lost" if not marks else "unresolved"] += 1
    return out


def long(arm, family, r) -> dict:
    """All four types keep arising by mutation."""
    _, resident, info = arm
    st = start(r, resident, family, info == "shuffled")
    o = run(st, RUN_STEPS, draw(r), family, info == "shuffled", MU, chunks=CHUNKS)
    return {"alive": st["n"], "people": o["people"].tolist(), **{k: o[k] for k in ("falls", "asked", "made", "refused")}}


def group(arm, family, r) -> dict:
    """Number of predators when all are of one type (true standing)."""
    st = start(r, arm[1], family, False)
    o = run(st, GROUP_STEPS, draw(r), family, False)
    return {"predators": float(o["people"].sum() / GROUP_STEPS)}


KINDS = {"single": (single, ARMS, POPS), "long": (long, LONG, RUNS), "group": (group, GROUPS, POPS)}


def tasks() -> list[tuple]:
    return [(k, f, a, b) for k, (_, arms, reps) in KINDS.items() for f in range(2) for a in range(len(arms)) for b in range(reps)]


def one(task) -> dict:
    kind, f, a, b = task
    r = np.random.default_rng([SEED, list(KINDS).index(kind), f, a, b])
    do, arms, _ = KINDS[kind]
    return {"kind": kind, "standing": STANDING[f], "arm": arms[a][0], "b": b, "r": do(arms[a], STANDING[f] == "family", r)}


# ---- judging ----
def rate(rows, seed) -> dict:
    """Share of invasions that took over: all trials not decided counted as lost, and as fixed; populations resampled.
    More than 1% undecided makes the arm invalid."""
    k = np.array([r["fixed"] for r in rows], float) / TRIALS
    top = np.array([TRIALS - r["lost"] for r in rows], float) / TRIALS
    pick = np.random.default_rng(seed).integers(0, len(rows), (N_BOOT, len(rows)))
    return {"low": k.mean(), "high": top.mean(), "low_boot": k[pick].mean(1), "high_boot": top[pick].mean(1),
            "valid": 100 * sum(TRIALS - r["lost"] - r["fixed"] for r in rows) <= TRIALS * len(rows)}


def versus(a, b) -> dict:
    """Difference in take-over chance, a minus b. Each end of the interval takes the undecided trials at their worst."""
    return {"difference": float(a["low"] - b["low"]), "low": float(np.quantile(a["low_boot"] - b["high_boot"], ALPHA / 2)),
            "high": float(np.quantile(a["high_boot"] - b["low_boot"], 1 - ALPHA / 2)), "valid": a["valid"] and b["valid"]}


def more_predators(a, b) -> dict:
    """Relative gain in the number of predators, a over b."""
    r = np.random.default_rng(0)
    a, b = np.array(a), np.array(b)
    q = a[r.integers(0, len(a), (N_BOOT, len(a)))].mean(1) / b[r.integers(0, len(b), (N_BOOT, len(b)))].mean(1) - 1
    return {"gain": float(a.mean() / b.mean() - 1), "low": float(np.quantile(q, ALPHA / 2)), "high": float(np.quantile(q, 1 - ALPHA / 2))}


def state(yes, valid=True) -> str:
    return "INVALID" if not valid else "YES" if yes else "NO"


def shares(rows) -> np.ndarray:
    """Share of non-givers and half-givers in each chunk of the second half, per run; 1 if the population died out."""
    out = np.ones((len(rows), CHUNKS - CHUNKS // 2))
    for i, r in enumerate(rows):
        if r["alive"]:
            p = np.array(r["people"])[CHUNKS // 2 :]
            out[i] = (p[:, NONE] + p[:, HALF]) / p.sum(1)
    return out


def lasts(x) -> int:
    """Runs in which giving prevails in nearly all judged chunks, the last one included."""
    return int((((x <= LOW).mean(1) >= LASTS) & (x[:, -1] <= LOW)).sum())


def judge(results) -> dict:
    cell: dict = {}
    for x in results:
        cell.setdefault((x["standing"], x["arm"]), {})[x["b"]] = x["r"]
    out = {}
    for f in STANDING:
        for name, want in ((a[0], reps) for _, arms, reps in KINDS.values() for a in arms):
            if sorted(cell.get((f, name), {})) != list(range(want)):
                raise ValueError(f"incomplete: {f} {name}")
        fix = {a[0]: rate([cell[f, a[0]][b] for b in range(POPS)], i) for i, a in enumerate(ARMS)}
        bad = {a[0]: shares([cell[f, a[0]][b] for b in range(RUNS)]) for a in LONG}
        comp = {"none": versus(fix["none"], fix["neutral"]), "half": versus(fix["half"], fix["neutral"]),
                "none_shuffled": versus(fix["none_shuffled"], fix["neutral_shuffled"]),
                "half_shuffled": versus(fix["half_shuffled"], fix["neutral_shuffled"]),
                "always": versus(fix["always"], fix["neutral"]), "giver_rare": versus(fix["giver_rare"], fix["neutral_rare"]),
                "giver_rare_against_none": versus(fix["giver_rare"], fix["none"])}
        n = {"kept": lasts(bad["from_giving"]), "lost_shuffled": int((bad["from_giving_shuffled"].mean(1) >= HIGH).sum()),
             "spread": lasts(bad["from_none"])}
        crowd = more_predators(*([cell[f, g[0]][b]["predators"] for b in range(POPS)] for g in GROUPS))
        level2 = {"non-givers kept out": state(comp["none"]["high"] < 0, comp["none"]["valid"]),
                  "half-givers kept out": state(comp["half"]["high"] < 0, comp["half"]["valid"]),
                  "control: non-givers take over": state(comp["none_shuffled"]["low"] > 0, comp["none_shuffled"]["valid"]),
                  "giving kept with mutation": state(n["kept"] >= NEED_RUNS),
                  "control: giving lost with mutation": state(n["lost_shuffled"] >= NEED_RUNS),
                  "more predators when all give": state(crowd["low"] > 0)}
        level1 = {"rare giver above neutral": state(comp["giver_rare"]["low"] > 0, comp["giver_rare"]["valid"]),
                  "rare giver above rare non-giver": state(comp["giver_rare_against_none"]["low"] > 0, comp["giver_rare_against_none"]["valid"]),
                  "giving spreads with mutation": state(n["spread"] >= NEED_RUNS)}
        types = {a[0]: np.mean([np.array(q["people"])[CHUNKS // 2 :].sum(0) / max(np.array(q["people"])[CHUNKS // 2 :].sum(), 1)
                                for q in cell[f, a[0]].values()], 0).round(4).tolist() for a in LONG}
        out[f] = {"mean_share_of_types": types, "fixation": {k: [float(v["low"]), float(v["high"])] for k, v in fix.items()}, "against": comp, "runs": n, "more_predators": crowd,
                  "mean_share_not_giving": {k: float(v.mean()) for k, v in bad.items()},
                  "level2": level2, "level1": level1, "level2_state": combine(level2.values()),
                  "level1_state": combine([*level2.values(), *level1.values()]),
                  "gifts": {a[0]: {k: sum(cell[f, a[0]][b][k] for b in range(POPS)) for k in ("asked", "made", "refused")} for a in ARMS}}
    s2, s1 = ([out[f][k] for f in STANDING] for k in ("level2_state", "level1_state"))
    return {"standing": out, "outcome": overall(s2), "level1": overall(s1)}


def combine(states) -> str:
    states = list(states)
    return "NO" if "NO" in states else "INVALID" if "INVALID" in states else "YES"


def overall(states) -> str:
    return "PASSED" if "YES" in states else "INVALID" if "INVALID" in states else "NOT PASSED"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=28)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=False)
    todo, results, t0 = tasks(), [], time.time()
    order = np.random.default_rng(1).permutation(len(todo))
    with ProcessPoolExecutor(a.workers) as pool, (a.out / "results.jsonl").open("w") as f:
        for n, job in enumerate(as_completed([pool.submit(one, todo[i]) for i in order]), 1):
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
    print("done", v["outcome"], "level 1:", v["level1"])


if __name__ == "__main__":
    main()
