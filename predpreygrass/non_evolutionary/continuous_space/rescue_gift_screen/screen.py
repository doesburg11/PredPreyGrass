"""Rescue gifts: can food given to a predator close to starving be worth at least 4 times its cost, often enough to
matter? Registered in PREREG.md. Uses the energy chain and the calibration of time_limited_births_screen unchanged.

    .conda/bin/python -m predpreygrass.non_evolutionary.continuous_space.rescue_gift_screen.screen --out <dir>
"""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from predpreygrass.non_evolutionary.continuous_space.time_limited_births_screen import screen as base
from predpreygrass.non_evolutionary.continuous_space.time_limited_births_screen.model import Chain, Params

# ---- registered settings (PREREG.md) ----
GIFTS = (1.0, 2.0, 4.0)  # energy handed over
RESCUE = (0.5, 1.0, 2.0, 3.0, 4.0, 5.0)  # a gift is due when the receiver's energy falls below this
KEEP = tuple(float(e) for e in range(3, 25))  # a giver has at least this much before giving
WAIT = (0.0, 0.25, 0.5, 0.75)  # and at least this part of the time limit still to wait (world B)
MATES = 2  # others within reach when somebody is close to starving
RATIO, COST, EFFECT = 4.0, 0.01, 0.02
WORLDS = ("A", "B", "B2")  # today's births; time limit T; time limit 2T
DX, FINE = 0.05, 0.025
BOOT, BOOT_SEED, BOOT_SHARE = 100, 0, 0.95
JOINT_LEVEL, EVENT_LEVEL = 8.0, 1.0  # for the measured correction: others with this much when one falls below that
H = 4000
FOOD_MAX, FOOD_TOLERANCE = 8.0, 0.02  # highest catch-rate factor tried; births must come within this of the target
WIDE_MATES = 10  # generous variant: ten others within reach, no correction for shared hunger


# ---- calibration ----------------------------------------------------------------


def joint_factor(episodes) -> dict:
    """When a predator falls below EVENT_LEVEL, how often do the others alive at that step hold at least JOINT_LEVEL,
    relative to the same share at all predator-steps? Below 1 when hunger strikes together."""
    at_event, at_all, n_event, n_all, others = 0.0, 0.0, 0, 0, 0.0
    for ep in episodes:
        t, pid, e = ep["t"], ep["pid"], ep["e_before"]
        steps = int(t.max()) + 1
        rich = e >= JOINT_LEVEL
        alive_n = np.bincount(t, minlength=steps)
        rich_n = np.bincount(t, weights=rich, minlength=steps)
        with_others = alive_n[t] > 1
        share = np.zeros(len(t))
        share[with_others] = (rich_n[t] - rich)[with_others] / (alive_n[t] - 1)[with_others]
        order = np.lexsort((t, pid))
        same = (pid[order][1:] == pid[order][:-1]) & (t[order][1:] == t[order][:-1] + 1)
        fell = same & (e[order][:-1] >= EVENT_LEVEL) & (e[order][1:] < EVENT_LEVEL) & (e[order][1:] > 0)
        event = order[1:][fell]
        at_event += share[event].sum()
        n_event += len(event)
        others += (alive_n[t] - 1)[event].sum()
        at_all += share.sum()
        n_all += len(t)
    if n_event == 0 or at_all == 0:
        raise ValueError("no falls, or never a rich other: the correction is undefined")
    ratio = (at_event / n_event) / (at_all / n_all)
    return {"events": n_event, "share_at_events": at_event / n_event, "share_always": at_all / n_all, "ratio": ratio,
            "factor": min(1.0, ratio), "others_alive_at_events": others / n_event}


# ---- one world --------------------------------------------------------------------


def chain_for(cal, world, dx=DX, lam_factor=1.0, horizon=H) -> Chain:
    limit = {"A": 0, "B": cal["T"], "B2": 2 * cal["T"]}[world]
    p = Params(lam=cal["lam"] * lam_factor, gains=np.asarray(cal["gains"]), m=cal["m"], T=limit, H=horizon, dx=dx)
    return Chain(p, "A" if world == "A" else "B")


def food_factor(cal, world, dx=DX, horizon=H) -> float:
    """Catch rate, relative to the measured one, at which a newborn has as many births as in world A at the measured
    rate: a birth limit lowers the number of predators until each finds that much more food. NaN if no factor up to FOOD_MAX brings births within the
    tolerance."""
    if world == "A":
        return 1.0
    target = chain_for(cal, "A", dx, 1.0, horizon).forward()[2]
    low, high = 1.0, FOOD_MAX
    if chain_for(cal, world, dx, high, horizon).forward()[2] < (1 - FOOD_TOLERANCE) * target:
        return float("nan")
    for _ in range(9):
        mid = 0.5 * (low + high) if high - low < 1 else (low * high) ** 0.5
        if chain_for(cal, world, dx, mid, horizon).forward()[2] < target:
            low = mid
        else:
            high = mid
    f = 0.5 * (low + high)
    got = chain_for(cal, world, dx, f, horizon).forward()[2]
    return f if abs(got / target - 1) <= FOOD_TOLERANCE else float("nan")


def policies(chain, factor, mates=MATES) -> list[dict]:
    """Every gift rule: ratio of benefit to cost, cost per gift, and the births that rescues add per life."""
    V = chain.backward()
    occ, starved, births = chain.forward()
    E = chain.energies()
    living = occ[:, 1:].sum()
    waits = WAIT if chain.T else (0.0,)
    tau = np.arange(chain.rows)
    events = {}
    for level in RESCUE:
        i = chain.index(level)
        high = occ.copy()
        high[:, :i] = 0.0
        landed = chain.step_forward(high)[0]
        landed[:, i:] = 0.0  # now below the level and alive
        events[level] = landed
    out = []
    for gift in GIFTS:
        k = chain.index(gift)
        gain = np.empty_like(V)
        gain[:, : chain.N - k] = V[:, k:] - V[:, : chain.N - k]
        gain[:, chain.N - k:] = V[:, -1:] - V[:, chain.N - k:]
        loss = np.zeros_like(V)
        loss[:, k:] = V[:, k:] - V[:, : chain.N - k]
        benefit = {lv: float((events[lv] * gain).sum() / max(events[lv].sum(), 1e-300)) for lv in RESCUE}
        for keep in KEEP:
            if keep <= gift:
                continue
            for wait in waits:
                mask = (E[None, :] >= keep - 1e-9) & (tau[:, None] >= wait * chain.T)
                weight = occ * mask
                if weight.sum() <= 1e-12:
                    continue
                cost = float((weight * loss).sum() / weight.sum())
                share = float(weight.sum() / living)
                at_hand = 1 - (1 - factor * share) ** mates
                for level in RESCUE:
                    n = float(events[level].sum())
                    added = n * at_hand * benefit[level]
                    out.append({"gift": gift, "rescue": level, "keep": keep, "wait": wait, "benefit": benefit[level],
                                "cost": cost, "ratio": benefit[level] / cost if cost > 0 else float("inf"),
                                "giver_share": share, "at_hand": at_hand, "events": n, "if_always_at_hand": n * benefit[level] / births,
                                "effect": added / births})
    return out, {"births": births, "starved": starved}


def meets(p, ratio=RATIO) -> bool:
    return p["ratio"] >= ratio and p["cost"] >= COST and p["effect"] >= EFFECT


def best(rows, ratio=RATIO) -> dict | None:
    """The rule that adds most among those worth `ratio` times a real cost."""
    ok = [p for p in rows if p["ratio"] >= ratio and p["cost"] >= COST]
    return max(ok, key=lambda p: p["effect"]) if ok else None


def world_result(args) -> dict:
    cal, factor, world, dx, horizon, food = args
    f = food_factor(cal, world, DX, horizon) if food is None else food
    if not np.isfinite(f):
        return {"world": world, "dx": dx, "horizon": horizon, "food": None, "resolved": False, "rows": []}
    rows, demo = policies(chain_for(cal, world, dx, f, horizon), factor)
    frequent = [p for p in rows if p["cost"] >= COST and p["effect"] >= EFFECT]
    b = best(rows)
    out = {"world": world, "dx": dx, "horizon": horizon, "food": f, **demo, "resolved": True, "best": b,
           "best_ratio_if_frequent": max(frequent, key=lambda p: p["ratio"]) if frequent else None,
           "best_at_ratio": {str(r): best(rows, r) for r in (1.5, 2, 3, 5)}, "rows": rows}
    out["best_by_mates"] = {str(n): best(reach(rows, factor, n)) for n in (1, 5, 10)}
    out["best_wide"] = best(reach(rows, 1.0, WIDE_MATES))
    return out


def reach(rows, factor, mates) -> list[dict]:
    """The same rules with another number of others within reach."""
    out = []
    for p in rows:
        hand = 1 - (1 - factor * p["giver_share"]) ** mates
        out.append({**p, "at_hand": hand, "effect": p["if_always_at_hand"] * hand})
    return out


KEYS = ("gift", "rescue", "keep", "wait")


def on_both(coarse, fine) -> dict:
    """Rules that meet the bars on both grids; the one with the largest effect on the fine grid is the candidate."""
    ok = [{tuple(p[q] for q in KEYS) for p in rows if meets(p)} for rows in (coarse, fine)]
    both = [p for p in fine if tuple(p[q] for q in KEYS) in ok[0] & ok[1]]
    return {"rules_coarse": len(ok[0]), "rules_fine": len(ok[1]), "rules_both": len(both),
            "candidate": max(both, key=lambda p: p["effect"]) if both else None}


# ---- bootstrap -----------------------------------------------------------------------

_EPISODES = None


def _load():
    global _EPISODES
    _EPISODES = base.load_episodes()


def _boot(args):
    seed, world, rule, food = args
    pick = np.random.default_rng(seed).integers(0, len(_EPISODES), len(_EPISODES))
    sample = [_EPISODES[i] for i in pick]
    cal = base.calibrate(sample)
    try:
        factor = joint_factor(sample)["factor"]
    except ValueError:
        return False
    r = world_result((cal, factor, world, DX, H, food))
    same = [p for p in r["rows"] if all(p[q] == rule[q] for q in KEYS)]
    return bool(same and meets(same[0]))


def status(resolved, row) -> str:
    if not resolved:
        return "unresolved"
    if row["candidate"]:
        return "passed" if row["bootstrap_share"] >= BOOT_SHARE else "not passed"
    return "unresolved" if row["rules_coarse"] or row["rules_fine"] else "not passed"


def outcome(states) -> str:
    return "PASSED" if "passed" in states else "INCONCLUSIVE" if "unresolved" in states else "NOT PASSED"


def verdict(cal, joint, workers) -> dict:
    factor = joint["factor"]
    with ProcessPoolExecutor(workers) as pool:
        coarse = list(pool.map(world_result, [(cal, factor, w, DX, H, None) for w in WORLDS]))
        fine = list(pool.map(world_result, [(cal, factor, w, FINE, H, c["food"] or float("nan"))
                                            for w, c in zip(WORLDS, coarse)]))
        extra = [("no food correction, B", (cal, factor, "B", DX, H, 1.0)),
                 ("no food correction, B2", (cal, factor, "B2", DX, H, 1.0)),
                 ("horizon 8000, A", (cal, factor, "A", DX, 2 * H, None)),
                 ("horizon 8000, B", (cal, factor, "B", DX, 2 * H, None)),
                 ("horizon 8000, B2", (cal, factor, "B2", DX, 2 * H, None))]
        reported = dict(zip([n for n, _ in extra], pool.map(world_result, [a for _, a in extra])))
    out = {"joint": joint, "worlds": {}, "reported": {}}
    for w, c, f in zip(WORLDS, coarse, fine):
        row = {"coarse": {k: v for k, v in c.items() if k != "rows"}, "fine": {k: v for k, v in f.items() if k != "rows"},
               **on_both(c["rows"], f["rows"])}
        if row["candidate"]:
            seeds = np.random.default_rng(BOOT_SEED).integers(0, 2**32, BOOT)
            with ProcessPoolExecutor(workers, initializer=_load) as pool:
                held = list(pool.map(_boot, [(int(s), w, row["candidate"], f["food"]) for s in seeds]))
            row["bootstrap_share"] = float(np.mean(held))
        row["status"] = status(c["resolved"] and f["resolved"], row)
        out["worlds"][w] = row
    out["reported"] = {n: {k: v for k, v in r.items() if k != "rows"} for n, r in reported.items()}
    states = {w: out["worlds"][w]["status"] for w in WORLDS}
    won = [w for w in WORLDS if states[w] == "passed"]
    out["outcome"] = outcome(list(states.values()))
    out["wide_effect"] = {w: (out["worlds"][w]["fine"].get("best_wide") or {}).get("effect") for w in WORLDS}
    out["passed_worlds"] = won
    return out, {f"{r['world']}_{r['dx']}": r["rows"] for r in coarse + fine}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=5)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=False)
    cal = json.loads((base.RESULTS / "calibration.json").read_text())
    joint = joint_factor(base.load_episodes())
    v, rows = verdict(cal, joint, a.workers)
    (a.out / "verdict.json").write_text(json.dumps(v, indent=1))
    (a.out / "rows.json").write_text(json.dumps(rows))
    print(json.dumps(v, indent=1))


if __name__ == "__main__":
    main()
