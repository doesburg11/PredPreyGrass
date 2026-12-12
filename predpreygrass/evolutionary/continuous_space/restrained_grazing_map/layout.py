"""Restrained grazing over grass layouts in PredPreyGrass grass (registered in PREREG.md).

Stage A (map): over cluster size, cluster spacing and where children land, (1) let the stop level evolve and (2) measure
what a lower stop level brings a gatherer over its life and costs its cluster-mates. A fixed rule picks at most three
layouts. Stage B (confirm, fresh seeds): evolution, single introductions of five over-grazers, and controls.

    M=predpreygrass.evolutionary.continuous_space.restrained_grazing_map.layout
    .conda/bin/python -m $M map --out <dir>
    .conda/bin/python -m $M confirm --map <map dir> --out <dir>
"""

from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import random
import sys
import time
from pathlib import Path

import numpy as np

from predpreygrass.evolutionary.continuous_space.restrained_grazing_map import fast
from predpreygrass.evolutionary.continuous_space.restrained_grazing_screen.screen import (
    burnin_counts,
    keeps_down,
    perm_greater,
    takeover,
    trial_summary,
)
from predpreygrass.evolutionary.continuous_space.restrained_grazing_screen.world import Config

# ---- registered settings (PREREG.md) ----
GRASS = 120
SIZES = (3, 5, 8, 12)  # patches per cluster
SPACINGS = (180, 270, 360, 540)  # mean distance between cluster centres
CONTROL_SIZE = 30
RESIDENT = 0.55
RESTRAINT = 0.5  # = MATURE: a patch grazed to this level or above never dies back
A_INVADERS = (0.45, 0.35, 0.2)
B_INVADERS = (0.45, 0.4, 0.3, 0.2, 0.1)
HIGH, LOW = 0.6, 0.2  # starts of the evolving runs
E_MU, E_SD, EVERY = 0.05, 0.05, 1000
BURN = 30_000
L_CAP = 200_000  # runs stop once the tracked gatherers are dead
A_E_RUNS, A_E_STEPS, A_E_PASS = 6, 1_000_000, 5
A_BURNINS, A_TRIALS = 20, 20
B_E_RUNS, B_E_STEPS, B_PASS = 20, 2_000_000, 15
B_BURNINS, B_TRIALS = 40, 50
T_BURNINS, T_TRIALS, T_HORIZON = 60, 100, 2_000_000
M_RUNS, M_STEPS, M_MU = 20, 400_000, 0.01
MAX_LAYOUTS = 3
N_BOOT = 10_000
KILL_HOURS = 10.0

# a world is (patches per cluster, spacing, children placed at random, grass: own / big / even)
LAYOUTS = [(k, s, rand, "own") for rand in (False, True) for k in SIZES for s in SPACINGS]
WORLDS = [(k, s, rand, g) for g in ("own", "big", "even") for rand in (False, True) for k in SIZES for s in SPACINGS]


def config(world, stops=(RESIDENT, RESIDENT), n=(40, 0)) -> Config:
    """Controls keep the world's size and its 120 patches and change only how the patches are clustered."""
    k, s, rand, grass = world
    side = s * math.sqrt(GRASS / k)
    size = CONTROL_SIZE if grass == "big" else k
    return Config(
        width=side,
        height=side,
        grass_count=GRASS,
        clustered=grass != "even",
        cluster_count=GRASS // size,
        cluster_spread=24 * math.sqrt(size / 5),
        random_placement=rand,
        stop_restrained=stops[0],
        stop_over=stops[1],
        n_restrained=n[0],
        n_over=n[1],
    )


def name(world) -> str:
    k, s, rand, g = world
    return f"k{k}_s{s}_{'rand' if rand else 'near'}" + ("" if g == "own" else f"_{g}")


def a_seed(world, kind: int, b: int) -> int:
    """Stage A kinds: 0 evolve from HIGH, 1 from LOW, 2-4 lifetime per invader, 5-8 alone (resident, invaders)."""
    return 10_000_000_000 + 1_000_000 * WORLDS.index(tuple(world)) + 100_000 * kind + 1_000 * b


def b_seed(c: int, arm: int, b: int) -> int:
    return 11_000_000_000 + 100_000_000 * c + 1_000_000 * arm + 1_000 * b


# ---- tasks ----
def stream(seed: int) -> int:
    return seed % 2**32  # numba's generator takes 32 bits


def evolve(world, start: float, steps: int, seed: int) -> dict:
    o = fast.run(fast.new(config(world, (start, start)), seed), steps, stream(seed), mu=E_MU, sd=E_SD, every=EVERY)
    n = o["counts"].sum(1)
    if o["steps"] < steps or n[-1] == 0:
        return {"extinct": True, "z": None, "z_mid": None, "pop": 0.0, "steps": o["steps"]}
    z, h = o["mean_stop"], len(n) // 2
    return {
        "extinct": False,
        "z": float(z[h:].mean()),
        "z_mid": float(z[h // 2 : h].mean()),
        "pop": float(n[h:].mean()),
        "steps": o["steps"],
        "time_restrained": float(np.mean(z[h:] >= RESTRAINT)),
        "low": float(o["low"][h:].mean()),
        "series": [round(float(q), 3) for q in z[EVERY // 100 - 1 :: EVERY // 100]],
    }


def burned(cfg: Config, seed: int) -> dict | None:
    o = fast.run(fast.new(cfg, seed), BURN, stream(seed))
    return o if len(o["agents"][0]) else None


def alone(world, level: float, seed: int) -> dict:
    """Mean population of gatherers that all stop at `level` (0 if they die out), after a burn-in."""
    o = fast.run(fast.new(config(world, (level, level)), seed), 2 * BURN, stream(seed), every=100)
    n = o["counts"].sum(1)
    return {"pop": float(n[len(n) // 2 :].mean()) if o["steps"] == 2 * BURN and n[-1] else 0.0}


def switched(st: dict, j: int, level: float) -> dict:
    a = [q.copy() for q in st["agents"]]
    a[4][j], a[5][j] = 1, level
    return {**st, "agents": tuple(a)}


def lifetime(world, resident: float, invader: float, seed: int, n_trials: int) -> dict:
    """One burn-in of residents; per trial one gatherer switched, against the same state and draws unswitched."""
    cfg = config(world, (resident, invader))
    st = burned(cfg, seed)
    if st is None:
        return {"alive": False, "n": 0, "trials": []}
    n0 = len(st["agents"][0])
    grp = fast.clusters(st, 2 * cfg.cluster_spread)
    out = []
    for q in range(n_trials):
        ts = seed + 1 + q
        j = int(np.random.default_rng(ts).integers(n0))
        mates = np.flatnonzero((grp == grp[j]) & (np.arange(n0) != j)) if grp[j] >= 0 else np.array([], int)
        rec = {"mates": int(len(mates))}
        for tag, s in (("sw", switched(st, j, invader)), ("cf", st)):
            o = fast.run(s, L_CAP, stream(ts), track=True)
            bred = np.bincount(o["parent"][(o["parent"] >= 0) & (o["nb"] > 0)], minlength=n0)
            rec.update(
                {
                    f"{tag}_births": int(o["nb"][j]),
                    f"{tag}_breeders": int(bred[j]),
                    f"{tag}_cens": bool(o["died"][j] < 0),
                    f"{tag}_kids_cens": int((o["died"][(o["parent"] >= 0) & (o["parent"] < n0)] < 0).sum()),
                    f"{tag}_mates": float(o["nb"][mates].mean()) if len(mates) else None,
                    f"{tag}_mates_breeders": float(bred[mates].mean()) if len(mates) else None,
                    f"{tag}_mates_cens": int((o["died"][mates] < 0).sum()),
                }
            )
        out.append(rec)
    return {"alive": True, "n": n0, "trials": out}


def introductions(world, resident: float, invader: float, seed: int) -> dict:
    st = burned(config(world, (resident, invader)), seed)
    if st is None:
        return {"burnin_alive": False, "trials": []}
    n0, out = len(st["agents"][0]), []
    for q in range(T_TRIALS):
        ts = seed + 1 + q
        j = int(np.random.default_rng(ts).integers(n0))
        o = fast.run(switched(st, j, invader), T_HORIZON, stream(ts), watch=1)
        typ = o["agents"][4]
        res = "extinct" if len(typ) == 0 else "lost" if not typ.any() else "fixed" if typ.all() else "unresolved"
        out.append({"outcome": res, "steps": int(o["steps"]), "reached_half": bool(o["reached_half"])})
    return {"burnin_alive": True, "resident_n": n0, "trials": out}


def maintain(world, invader: float, seed: int) -> dict:
    o = fast.run(fast.new(config(world, (RESIDENT, invader), (36, 4)), seed), M_STEPS, stream(seed), mu=M_MU, every=100)
    c = o["counts"].astype(float)
    n = c.sum(1)
    if o["steps"] < M_STEPS or n[-1] == 0:
        return {"extinct": True, "d_long": None, "d_end": None, "pop_long": 0.0, "R_end": 0, "U_end": 0}
    d, h = c[:, 1] / np.maximum(n, 1), len(n)
    return {
        "extinct": False,
        "d_long": float(d[h // 2 :].mean()),
        "d_end": float(d[-(h // 20) :].mean()),
        "pop_long": float(n[h // 2 :].mean()),
        "R_end": int(c[-1, 0]),
        "U_end": int(c[-1, 1]),
    }


# ---- summaries ----
def boot(units, alpha: float = 0.05) -> list[float] | None:
    """Mean over trials and a 1 - alpha interval resampling burn-ins."""
    us = [np.asarray(u, float) for u in units if len(u)]
    if len(us) < 2:
        return None
    sums, lens = np.array([u.sum() for u in us]), np.array([len(u) for u in us])
    idx = np.random.default_rng(0).integers(len(us), size=(N_BOOT, len(us)))
    b = sums[idx].sum(1) / lens[idx].sum(1)
    lo, hi = np.percentile(b, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return [float(sums.sum() / lens.sum()), float(lo), float(hi)]


def life_summary(rows, alpha: float = 0.05) -> dict:
    live = [r for r in rows if r["alive"]]
    tr = [t for r in live for t in r["trials"]]

    def ci(a, b, need=False):
        return boot([[t[a] - t[b] for t in r["trials"] if t["mates"] or not need] for r in live], alpha)

    out = {
        "burnins": len(rows),
        "alive": len(live),
        "trials": len(tr),
        "with_mates": sum(t["mates"] > 0 for t in tr),
        "N": float(np.mean([r["n"] for r in live])) if live else 0.0,
        "mates_mean": float(np.mean([t["mates"] for t in tr])) if tr else 0.0,
        "cens": sum(t[f"{g}_{x}"] for t in tr for g in ("sw", "cf") for x in ("cens", "mates_cens", "kids_cens")),
        "cluster_total": boot(
            [
                [
                    t["sw_births"] - t["cf_births"] + t["mates"] * (t["sw_mates"] - t["cf_mates"])
                    for t in r["trials"]
                    if t["mates"]
                ]
                for r in live
            ],
            alpha,
        ),
    }
    for x, s in (("births", ""), ("breeders", "_breeders")):
        out["self" + s] = ci(f"sw_{x}", f"cf_{x}")
        out["relative" + s] = ci(f"sw_{x}", f"sw_mates{s}", True)
        out["harm" + s] = ci(f"sw_mates{s}", f"cf_mates{s}", True)
    return out


def above(c) -> bool:
    return c is not None and c[1] > 0


def below(c) -> bool:
    return c is not None and c[2] < 0


def is_dilemma(x: dict, s: str = "") -> bool:
    """The lower stop level pays the switcher, puts it ahead of its cluster-mates, and costs them."""
    return above(x["self" + s]) and above(x["relative" + s]) and below(x["harm" + s])


def loss_alone(res, low, alpha: float = 0.05) -> list[float] | None:
    """Population of residents alone minus that of over-grazers alone: mean and 1 - alpha bootstrap interval."""
    a, b = np.array([r["pop"] for r in res]), np.array([r["pop"] for r in low])
    rng = np.random.default_rng(0)
    d = a[rng.integers(len(a), size=(N_BOOT, len(a)))].mean(1) - b[rng.integers(len(b), size=(N_BOOT, len(b)))].mean(1)
    lo, hi = np.percentile(d, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return [float(a.mean() - b.mean()), float(lo), float(hi)]


def restrained(r: dict) -> bool:
    return not r["extinct"] and r["z"] >= RESTRAINT


def lost(r: dict) -> bool:
    return not r["extinct"] and r["z"] < RESTRAINT


def evo_summary(rows) -> dict:
    live = [r for r in rows if not r["extinct"]]
    return {
        "runs": len(rows),
        "restrained": sum(map(restrained, rows)),
        "lost": sum(map(lost, rows)),
        "extinct": len(rows) - len(live),
        "z": float(np.mean([r["z"] for r in live])) if live else None,
        "pop": float(np.mean([r["pop"] for r in live])) if live else None,
        "time_restrained": float(np.mean([r["time_restrained"] for r in live])) if live else None,
        "low": float(np.mean([r["low"] for r in live])) if live else None,
    }


# ---- stage A ----
def map_tasks() -> list[tuple]:
    t = [("evolve", w, i, b) for w in WORLDS for i in ((0, 1) if w[3] == "own" else (0,)) for b in range(A_E_RUNS)]
    t += [("alone", w, i, b) for w in LAYOUTS for i in range(1 + len(A_INVADERS)) for b in range(A_BURNINS)]
    return t + [("life", w, i, b) for w in LAYOUTS for i in range(len(A_INVADERS)) for b in range(A_BURNINS)]


def map_one(task) -> dict:
    kind, w, i, b = task
    if kind == "evolve":
        r = evolve(w, (HIGH, LOW)[i], A_E_STEPS, a_seed(w, i, b))
    elif kind == "alone":
        r = alone(w, ((RESIDENT,) + A_INVADERS)[i], a_seed(w, 5 + i, b))
    else:
        r = lifetime(w, RESIDENT, A_INVADERS[i], a_seed(w, 2 + i, b), A_TRIALS)
    return {"kind": kind, "world": list(w), "i": i, "b": b, "r": r}


def judge_map(results) -> dict:
    by: dict = {}
    for r in sorted(results, key=lambda r: r["b"]):
        by.setdefault((r["kind"], tuple(r["world"]), r["i"]), []).append(r["r"])
    table = {}
    for w in LAYOUTS:
        ctl = {g: evo_summary(by[("evolve", w[:3] + (g,), 0)]) for g in ("big", "even")}
        life = {str(u): life_summary(by[("life", w, i)]) for i, u in enumerate(A_INVADERS)}
        loss = {str(u): loss_alone(by[("alone", w, 0)], by[("alone", w, i + 1)]) for i, u in enumerate(A_INVADERS)}
        row = {
            "world": list(w),
            "loss_alone": loss,
            "high": evo_summary(by[("evolve", w, 0)]),
            "low": evo_summary(by[("evolve", w, 1)]),
            "control": ctl,
            "life": life,
            "dilemmas": [
                u for u, x in life.items() if is_dilemma(x) and above(loss[u]) and x["cens"] == 0 and x["alive"] >= 18
            ],
        }
        row["kept"] = row["high"]["restrained"] >= A_E_PASS
        row["use_control"] = next((g for g in ("big", "even") if ctl[g]["lost"] >= A_E_PASS), None)
        row["candidate"] = bool(row["kept"] and row["dilemmas"] and row["use_control"])
        row["cost"] = max([life[u]["self"][0] for u in row["dilemmas"]], default=0.0)
        table[name(w)] = row
    c = sorted(
        (v for v in table.values() if v["candidate"]),
        key=lambda v: (-v["high"]["restrained"], -v["cost"], LAYOUTS.index(tuple(v["world"]))),
    )
    return {
        "table": table,
        "n_kept": sum(v["kept"] for v in table.values()),
        "n_dilemma": sum(bool(v["dilemmas"]) for v in table.values()),
        "n_both": sum(bool(v["kept"] and v["dilemmas"]) for v in table.values()),
        "n_candidates": len(c),
        "candidates": [{"world": v["world"], "control": v["use_control"]} for v in c[:MAX_LAYOUTS]],
    }


# ---- stage B ----
B_ARMS = (
    ["E_high", "E_low", "E_control", "N", "N_control"]
    + [f"L_{u}" for u in B_INVADERS]
    + [f"D_{u}" for u in B_INVADERS]
    + [f"C_{u}" for u in B_INVADERS]
    + [f"M_{u}" for u in B_INVADERS]
    + ["L_rare", "R", "R_N", "P_res"]
    + [f"P_{u}" for u in B_INVADERS]
)
B_UNITS = {
    "E": B_E_RUNS,
    "N": T_BURNINS,
    "D": T_BURNINS,
    "C": T_BURNINS,
    "L": B_BURNINS,
    "M": M_RUNS,
    "R": T_BURNINS,
    "P": B_BURNINS,
}


def confirm_tasks(cands) -> list[tuple]:
    return [
        (c, tuple(x["world"]), x["control"], a, b)
        for c, x in enumerate(cands)
        for a in B_ARMS
        for b in range(B_UNITS[a[0]])
    ]


def confirm_one(task) -> dict:
    c, w, g, arm, b = task
    seed, ctl = b_seed(c, B_ARMS.index(arm), b), w[:3] + (g,)
    head, _, tail = arm.partition("_")
    if head == "E":
        r = evolve(ctl if tail == "control" else w, LOW if tail == "low" else HIGH, B_E_STEPS, seed)
    elif head == "N":
        r = introductions(ctl if tail else w, RESIDENT, RESIDENT, seed)
    elif head == "R":  # one restrained gatherer, or one neutral label, among over-grazers
        r = introductions(w, LOW, LOW if tail else RESIDENT, seed)
    elif head == "P":
        r = alone(w, RESIDENT if tail == "res" else float(tail), seed)
    elif arm == "L_rare":  # one restrained gatherer among over-grazers
        r = lifetime(w, LOW, RESIDENT, seed, B_TRIALS)
    elif head == "L":
        r = lifetime(w, RESIDENT, float(tail), seed, B_TRIALS)
    elif head == "M":
        r = maintain(w, float(tail), seed)
    else:
        r = introductions(ctl if head == "C" else w, RESIDENT, float(tail), seed)
    return {"cand": c, "arm": arm, "b": b, "r": r}


def worst_case(rows):
    """Fixed or unresolved trials per burn-in: for the arm a claim says is lower."""
    live = [r for r in rows if r["burnin_alive"]]
    return (
        np.array([sum(t["outcome"] in ("fixed", "unresolved") for t in r["trials"]) for r in live], float),
        np.array([len(r["trials"]) for r in live], float),
    )


def judge_confirm(cands, results) -> dict:
    k, out = len(cands), {}
    bar, alpha = 0.01 / (k * len(B_INVADERS)), 0.05 / (k * len(B_INVADERS))
    for c, x in enumerate(cands):
        rows = {
            a: [r["r"] for r in sorted((r for r in results if r["cand"] == c and r["arm"] == a), key=lambda r: r["b"])]
            for a in B_ARMS
        }
        tr = {a: trial_summary(rows[a]) for a in B_ARMS if a[0] in "NDCR"}

        def gt(a, b):
            return perm_greater(burnin_counts(rows[a]), worst_case(rows[b]))

        def ok(a):
            t = tr[a]
            return bool(
                t["burnins_alive"] >= 45
                and t["trials"]
                and t["unresolved"] <= 0.05 * t["trials"]
                and t["extinct"] <= 0.05 * t["trials"]
            )

        def ok_neutral(a):
            return bool(ok(a) and 0.25 / tr[a]["resident_N"] <= tr[a]["rho"] <= 4 / tr[a]["resident_N"])

        evo = {a: evo_summary(rows[a]) for a in ("E_high", "E_low", "E_control")}
        inv = {}
        for u in map(str, B_INVADERS):
            life = life_summary(rows[f"L_{u}"], alpha)
            m = rows[f"M_{u}"]
            q = {
                "life": life,
                "p_below": gt("N", f"D_{u}"),
                "p_above": gt(f"D_{u}", "N"),
                "p_control_above": gt(f"C_{u}", "N_control"),
                "kept": sum(map(keeps_down, m)),
                "takeover": sum(map(takeover, m)),
                "extinct": sum(r["extinct"] for r in m),
            }
            q["loss_alone"] = loss_alone(rows["P_res"], rows[f"P_{u}"], alpha)
            q["dilemma"] = (
                "INVALID"
                if life["cens"] or life["alive"] < 30
                else "YES"
                if is_dilemma(life) and above(q["loss_alone"])
                else "NO"
            )
            q["dilemma_breeding_offspring"] = is_dilemma(life, "_breeders")
            q["reading"] = (
                "INVALID"
                if not (ok(f"D_{u}") and ok_neutral("N"))
                else "RESISTS"
                if q["p_below"] < bar and q["kept"] >= B_PASS
                else "TAKES OVER"
                if q["p_above"] < bar and q["takeover"] >= B_PASS
                else "INVADES"
                if q["p_above"] < bar
                else "MIXED"
            )
            q["control"] = (
                "INVALID"
                if not (ok(f"C_{u}") and ok_neutral("N_control"))
                else "INVADES"
                if q["p_control_above"] < bar
                else "NOT SHOWN"
            )
            inv[u] = q
        tempting = [q for q in inv.values() if q["dilemma"] == "YES"]
        valid = all(
            "INVALID" not in (q["reading"], q["dilemma"], q["control"]) and q["extinct"] <= 5 for q in inv.values()
        ) and all(e["extinct"] <= 5 for e in evo.values())
        l2 = bool(
            evo["E_high"]["restrained"] >= B_PASS
            and all(q["reading"] == "RESISTS" for q in inv.values())
            and evo["E_control"]["lost"] >= B_PASS
        )
        l2d = bool(l2 and tempting and all(q["control"] == "INVADES" for q in tempting))
        rare = life_summary(rows["L_rare"], alpha)
        rise = evo["E_low"]["restrained"] >= B_PASS
        inv_n = [1 / r["resident_n"] for r in rows["R"] if r["burnin_alive"]]
        spread = {
            "p_above_neutral": gt("R", "R_N"),
            "p_above_over_grazer": gt("R", f"D_{LOW}"),
            "mean_1_over_N": float(np.mean(inv_n)) if inv_n else None,
        }
        spreads = bool(
            inv_n
            and spread["p_above_neutral"] < bar
            and spread["p_above_over_grazer"] < bar
            and tr["R"]["rho"] > spread["mean_1_over_N"]
        )
        valid1 = valid and ok("R") and ok_neutral("R_N") and rare["cens"] == 0 and rare["alive"] >= 30
        out[name(tuple(x["world"]))] = {
            "world": x["world"],
            "control": x["control"],
            "bar": bar,
            "evolution": evo,
            "invaders": inv,
            "trials": tr,
            "rare_restrained": rare,
            "valid": valid,
            "tempting": [u for u, q in inv.items() if q["dilemma"] == "YES"],
            "level2": "INVALID" if not valid else "MET" if l2 else "NOT MET",
            "level2_with_dilemma": bool(valid and l2d),
            "restraint_evolves_from_low": bool(rise),
            "rare_restraint": spread,
            "rare_restraint_spreads": spreads,
            "valid_level1": bool(valid1),
            "rare_restraint_costs": bool(below(rare["self"])),
            "level1_with_dilemma": bool(valid1 and l2d and rise and spreads and below(rare["self"])),
        }
    return {
        "layouts": out,
        "level2_with_dilemma": any(v["level2_with_dilemma"] for v in out.values()),
        "level1_with_dilemma": any(v["level1_with_dilemma"] for v in out.values()),
    }


# ---- running ----
def run_tasks(fn, tasks, out: Path, workers: int) -> list[dict]:
    out.mkdir(parents=True, exist_ok=False)
    (out / "meta.json").write_text(
        json.dumps(
            {
                "started": time.strftime("%Y-%m-%d %H:%M:%S"),
                "tasks": len(tasks),
                "workers": workers,
                "python": sys.version,
            },
            indent=1,
        )
    )
    todo = list(tasks)
    random.Random(5).shuffle(todo)
    t0, results = time.time(), []
    with mp.Pool(workers) as pool, open(out / "results.jsonl", "w") as fh:
        it = pool.imap_unordered(fn, todo, chunksize=1)
        for i in range(1, len(todo) + 1):
            try:
                r = it.next(timeout=max(0.01, KILL_HOURS * 3600 - (time.time() - t0)))
            except mp.TimeoutError:
                pool.terminate()
                (out / "KILLED.txt").write_text(f"time budget of {KILL_HOURS} h reached at {i - 1} tasks\n")
                sys.exit(2)
            fh.write(json.dumps(r) + "\n")
            fh.flush()
            results.append(r)
            if i % 100 == 0:
                print(f"{i}/{len(todo)} tasks, {(time.time() - t0) / 60:.1f} min", flush=True)
    return results


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["map", "confirm"])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--map", type=Path)
    ap.add_argument("--workers", type=int, default=30)
    a = ap.parse_args()
    if a.stage == "map":
        v = judge_map(run_tasks(map_one, map_tasks(), a.out, a.workers))
    else:
        cands = json.loads((a.map / "verdict.json").read_text())["candidates"]
        if not cands:
            print("no candidates: stage B is not run")
            return
        v = judge_confirm(cands, run_tasks(confirm_one, confirm_tasks(cands), a.out, a.workers))
    (a.out / "verdict.json").write_text(json.dumps(v, indent=1))
    print("done", a.stage, flush=True)


if __name__ == "__main__":
    main()
