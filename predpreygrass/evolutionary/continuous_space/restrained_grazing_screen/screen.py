"""Restrained grazing screen in PredPreyGrass grass (registered in PREREG.md).

Part A: single-mutant invasion trials with a label-only neutral baseline and a mechanism-off control (grass spread
evenly). Part B: maintenance under recurrent mutation. Part C: the lifetime payoff of over-grazing to the individual
(the same gatherer switched vs unswitched, same state and seed), the dilemma test of EvolvedCooperation
restrained_grazing step 3.

    .conda/bin/python -m predpreygrass.evolutionary.continuous_space.restrained_grazing_screen.screen --out <dir>
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
import multiprocessing as mp
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from predpreygrass.evolutionary.continuous_space.restrained_grazing_screen.world import OVER, RESTRAINED, Config, World

WORKERS = 30
BURNIN_STEPS = 30_000
N_BURNIN = 25
N_TRIALS = 40
HORIZON = 400_000
M_STEPS = 100_000
M_SEEDS = 20
M_MU = 0.01
STARTS = {"common": (36, 4), "rare": (4, 36)}
L_CAP = 30_000
GROUP_RADIUS = 48.0  # a gatherer's group: the cluster of the nearest patch within 2 cluster spreads
N_PERM = 10_000
N_BOOT = 10_000

R_STOP, D_STOP = 0.6, 0.2
# trial arms: (grass clustered, resident type, stop levels (restrained label, over label))
TRIAL_ARMS = {
    "D_P": (True, RESTRAINED, (R_STOP, D_STOP)),
    "D_N": (True, RESTRAINED, (R_STOP, R_STOP)),
    "D_W": (False, RESTRAINED, (R_STOP, D_STOP)),
    "D_NW": (False, RESTRAINED, (R_STOP, R_STOP)),
    "R_P": (True, OVER, (R_STOP, D_STOP)),
    "R_N": (True, OVER, (D_STOP, D_STOP)),
}
# maintenance arms: (clustered, stops, starts)
MAINT_ARMS = {
    "M_P": (True, (R_STOP, D_STOP), ("common", "rare")),
    "M_W": (False, (R_STOP, D_STOP), ("common",)),
    "M_N": (True, (R_STOP, R_STOP), ("common",)),  # neutral, reported
}
# lifetime arms: (clustered, resident, stops)
LIFE_ARMS = {
    "L_D_P": (True, RESTRAINED, (R_STOP, D_STOP)),
    "L_D_W": (False, RESTRAINED, (R_STOP, D_STOP)),
    "L_R_P": (True, OVER, (R_STOP, D_STOP)),
    "L_D_N": (True, RESTRAINED, (R_STOP, R_STOP)),
}
T_IDX = {k: i + 1 for i, k in enumerate(TRIAL_ARMS)}
M_IDX = {k: i + 1 for i, k in enumerate(MAINT_ARMS)}
L_IDX = {k: i + 1 for i, k in enumerate(LIFE_ARMS)}


def cfg(clustered: bool, stops, n_r: int, n_d: int, mu: float = 0.0) -> Config:
    return Config(clustered=clustered, stop_restrained=stops[0], stop_over=stops[1], n_restrained=n_r, n_over=n_d,
                  mu=mu)


def burnin_seed(arm: str, b: int) -> int:
    return 7_000_000_000 + 10_000_000 * T_IDX[arm] + 1_000 * b


def maint_seed(arm: str, start: str, s: int) -> int:
    return 7_500_000_000 + 10_000_000 * M_IDX[arm] + 1_000_000 * list(STARTS).index(start) + s


def life_seed(arm: str, b: int) -> int:
    return 8_000_000_000 + 10_000_000 * L_IDX[arm] + 1_000 * b


def burn_in(clustered: bool, resident: int, stops, seed: int):
    n_r, n_d = (40, 0) if resident == RESTRAINED else (0, 40)
    w = World(cfg(clustered, stops, n_r, n_d), seed)
    w.run(BURNIN_STEPS)
    return w if len(w.x) else None


def trial_task(args) -> dict:
    arm, b = args
    clustered, resident, stops = TRIAL_ARMS[arm]
    bs = burnin_seed(arm, b)
    t0 = time.time()
    w0 = burn_in(clustered, resident, stops, bs)
    if w0 is None:
        return {"kind": "trial", "arm": arm, "burnin": b, "burnin_alive": False, "trials": [], "resident_n": 0}
    trials = []
    for k in range(N_TRIALS):
        ts = bs + 1 + k
        w = w0.clone()
        w.reseed(ts)
        j = int(np.random.default_rng(ts).integers(len(w.x)))
        w.typ[j] = 1 - w.typ[j]
        watch = int(w.typ[j])
        reached_half = False
        outcome, steps = "unresolved", HORIZON
        for s in range(HORIZON):
            w.step()
            n = len(w.x)
            if n == 0:
                outcome, steps = "extinct", s + 1
                break
            nw = int(np.sum(w.typ == watch))
            reached_half = reached_half or nw >= n / 2
            if nw == 0:
                outcome, steps = "lost", s + 1
                break
            if nw == n:
                outcome, steps = "fixed", s + 1
                break
        trials.append({"outcome": outcome, "steps": steps, "reached_half": reached_half})
    return {"kind": "trial", "arm": arm, "burnin": b, "burnin_alive": True, "resident_n": len(w0.x),
            "trials": trials, "secs": time.time() - t0}


def maint_task(args) -> dict:
    arm, start, s = args
    clustered, stops, _ = MAINT_ARMS[arm]
    n_r, n_d = STARTS[start]
    seed = maint_seed(arm, start, s)
    w = World(cfg(clustered, stops, n_r, n_d, M_MU), seed)
    series = []
    births0 = 0
    for t in range(M_STEPS):
        w.step()
        if (t + 1) % 100 == 0:
            series.append(w.counts())
        if t + 1 == M_STEPS // 2:
            births0 = w.births
        if len(w.x) == 0:
            break
    arr = np.array(series, dtype=float).reshape(-1, 2)
    extinct = len(w.x) == 0
    half = arr[len(arr) // 2:]
    tail = arr[-max(1, len(arr) // 20):]

    def dshare(a):
        tot = a.sum(1)
        ok = tot > 0
        return float(np.mean(a[ok, 1] / tot[ok])) if ok.any() else float("nan")

    return {"kind": "maint", "arm": arm, "start": start, "seed": s, "extinct": extinct,
            "d_long": dshare(half), "d_end": dshare(tail), "pop_long": float(half.sum(1).mean()) if len(half) else 0.0,
            "R_end": int(arr[-1, 0]) if len(arr) else 0, "U_end": int(arr[-1, 1]) if len(arr) else 0,
            "births_per_step": (w.births - births0) / (M_STEPS / 2), "series": arr.astype(np.uint16).tolist()}


def life_task(args) -> dict:
    arm, b = args
    clustered, resident, stops = LIFE_ARMS[arm]
    bs = life_seed(arm, b)
    w0 = burn_in(clustered, resident, stops, bs)
    if w0 is None:
        return {"kind": "life", "arm": arm, "burnin": b, "burnin_alive": False, "trials": []}
    trials = []
    grp = w0.groups(GROUP_RADIUS)
    for k in range(N_TRIALS):
        ts = bs + 1 + k
        j = int(np.random.default_rng(ts).integers(len(w0.x)))
        ident = int(w0.ids[j])
        mates = [int(w0.ids[i]) for i in range(len(w0.x)) if i != j and grp[j] >= 0 and grp[i] == grp[j]]
        before = {i: w0.own_births.get(i, 0) for i in [ident, *mates]}
        out = {}
        for label, switch in (("switched", True), ("unswitched", False)):
            w = w0.clone()
            w.reseed(ts)
            if switch:
                w.typ[j] = 1 - w.typ[j]
            follow = [ident, *mates] if switch else [ident]
            w.run_until_all_dead(follow, L_CAP)
            births = {i: w.own_births.get(i, 0) - before[i] for i in follow}
            out[label] = (births, [i for i in follow if i not in w.died_at])
        sw, un = out["switched"], out["unswitched"]
        trials.append({"switched": sw[0][ident], "unswitched": un[0][ident],
                       "censored": ident in sw[1] or ident in un[1],
                       "n_mates": len(mates),
                       "mates_mean": float(np.mean([sw[0][i] for i in mates])) if mates else None,
                       "mates_censored": sum(i in sw[1] for i in mates)})
    return {"kind": "life", "arm": arm, "burnin": b, "burnin_alive": True, "trials": trials}


# ---- judging (same rules as EvolvedCooperation restrained_grazing step 2, plus the step-3 payoff test) ----
def keeps_down(r: dict) -> bool:
    if r["extinct"]:
        return False
    return r["pop_long"] >= 40 and r["R_end"] + r["U_end"] >= 20 and r["d_long"] <= 0.25 and r["d_end"] <= 0.25


def takeover(r: dict) -> bool:
    return (not r["extinct"]) and r["d_long"] >= 0.75 and r["d_end"] >= 0.75


def burnin_counts(rows):
    alive = [r for r in rows if r["burnin_alive"]]
    fixed = np.array([sum(t["outcome"] == "fixed" for t in r["trials"]) for r in alive], dtype=float)
    n = np.array([len(r["trials"]) for r in alive], dtype=float)
    return fixed, n


def perm_greater(a, b, n_perm: int = N_PERM) -> float:
    """One-sided permutation p for pooled rho_a > rho_b, permuting burn-ins between the two arms."""
    fa, na = a
    fb, nb = b
    if na.sum() == 0 or nb.sum() == 0:
        return float("nan")
    obs = fa.sum() / na.sum() - fb.sum() / nb.sum()
    f, n, k = np.concatenate([fa, fb]), np.concatenate([na, nb]), len(fa)
    rng = np.random.default_rng(0)
    hits = 0
    for _ in range(n_perm):
        idx = rng.permutation(len(f))
        ia, ib = idx[:k], idx[k:]
        hits += f[ia].sum() / n[ia].sum() - f[ib].sum() / n[ib].sum() >= obs - 1e-12
    return (hits + 1) / (n_perm + 1)


def boot_ci(units, seed: int = 0):
    units = [np.asarray(u, float) for u in units if len(u)]
    sums = np.array([u.sum() for u in units])
    lens = np.array([len(u) for u in units])
    idx = np.random.default_rng(seed).integers(len(units), size=(N_BOOT, len(units)))
    boot = sums[idx].sum(1) / lens[idx].sum(1)
    return float(sums.sum() / lens.sum()), float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))


def trial_summary(rows) -> dict:
    alive = [r for r in rows if r["burnin_alive"]]
    trials = [t for r in alive for t in r["trials"]]
    oc = {k: sum(t["outcome"] == k for t in trials) for k in ("fixed", "lost", "unresolved", "extinct")}
    n = len(trials)
    lost_t = [t["steps"] for t in trials if t["outcome"] == "lost"]
    fix_t = [t["steps"] for t in trials if t["outcome"] == "fixed"]
    return {"burnins_alive": len(alive), "trials": n, **oc, "rho": oc["fixed"] / n if n else float("nan"),
            "resident_N": float(np.mean([r["resident_n"] for r in alive])) if alive else float("nan"),
            "reached_half": sum(t["reached_half"] for t in trials),
            "mean_steps_to_loss": float(np.mean(lost_t)) if lost_t else None,
            "mean_steps_to_fix": float(np.mean(fix_t)) if fix_t else None}


def judge(results: list[dict]) -> dict:
    tr = {a: trial_summary([r for r in results if r["kind"] == "trial" and r["arm"] == a]) for a in TRIAL_ARMS}
    cnt = {a: burnin_counts([r for r in results if r["kind"] == "trial" and r["arm"] == a]) for a in TRIAL_ARMS}
    mt: dict = {}
    for r in results:
        if r["kind"] == "maint":
            mt.setdefault((r["arm"], r["start"]), []).append(r)
    life = {}
    for a in LIFE_ARMS:
        rows = [r for r in results if r["kind"] == "life" and r["arm"] == a and r["burnin_alive"]]
        trials = [t for r in rows for t in r["trials"]]
        units = [[t["switched"] - t["unswitched"] for t in r["trials"]] for r in rows]
        gunits = [[t["switched"] - t["mates_mean"] for t in r["trials"] if t["n_mates"]] for r in rows]
        n_m = sum(t["n_mates"] for t in trials)
        life[a] = {"burnins_alive": len(rows), "trials": len(trials),
                   "self_diff": boot_ci(units) if trials else None,
                   "trials_with_mates": sum(1 for t in trials if t["n_mates"]),
                   "group_diff": boot_ci(gunits) if any(gunits) else None,
                   "all_pairs_equal": all(t["switched"] == t["unswitched"] for t in trials),
                   "censored_share": sum(t["censored"] for t in trials) / len(trials) if trials else None,
                   "mates_censored_share": sum(t["mates_censored"] for t in trials) / n_m if n_m else None,
                   "switched_mean": float(np.mean([t["switched"] for t in trials])) if trials else None,
                   "unswitched_mean": float(np.mean([t["unswitched"] for t in trials])) if trials else None}

    def v1(a):
        t = tr[a]
        return (t["burnins_alive"] >= 20 and t["trials"] > 0 and t["unresolved"] <= 0.05 * t["trials"]
                and t["extinct"] <= 0.05 * t["trials"])

    def v2(a):
        n = tr[a]["resident_N"]
        return bool(n > 0 and 0.25 / n <= tr[a]["rho"] <= 4 / n)

    def v_life(a):
        x = life[a]
        return (x["burnins_alive"] >= 20 and x["censored_share"] is not None and x["censored_share"] <= 0.05
                and (x["mates_censored_share"] is None or x["mates_censored_share"] <= 0.05))

    p_I2 = perm_greater(cnt["D_N"], cnt["D_P"])
    p_CW = perm_greater(cnt["D_W"], cnt["D_NW"])
    p_I1a = perm_greater(cnt["R_P"], cnt["R_N"])
    p_I1b = perm_greater(cnt["R_P"], cnt["D_P"])
    m2 = sum(keeps_down(r) for r in mt[("M_P", "common")])
    m1 = sum(keeps_down(r) for r in mt[("M_P", "rare")])
    cw = sum(takeover(r) for r in mt[("M_W", "common")])
    w_ext = sum(r["extinct"] for r in mt[("M_W", "common")])
    above = bool(tr["R_P"]["resident_N"] > 0 and tr["R_P"]["rho"] > 1 / tr["R_P"]["resident_N"])
    C = p_CW < 0.01 and cw >= 15
    valid2 = all(v1(a) for a in ("D_P", "D_N", "D_W", "D_NW")) and v2("D_N") and v2("D_NW") and w_ext <= 5
    valid1 = all(v1(a) for a in ("R_P", "R_N", "D_P", "D_W", "D_NW")) and v2("R_N") and v2("D_NW") and w_ext <= 5
    l2 = p_I2 < 0.01 and m2 >= 15 and C
    l1 = p_I1a < 0.01 and above and p_I1b < 0.01 and m1 >= 15 and C
    sd = life["L_D_P"]["self_diff"]
    gd = life["L_D_P"]["group_diff"]
    v5 = bool(life["L_D_N"]["trials"] > 0 and life["L_D_N"]["all_pairs_equal"])
    valid_d = v_life("L_D_P") and v5 and gd is not None
    if not valid_d:
        dil = "INVALID"
    elif sd[1] > 0 and gd[1] > 0:
        dil = "DILEMMA"  # over-grazing pays the gatherer itself and puts it ahead of its cluster-mates
    elif sd[2] <= 0:
        dil = "NO_LASTING_COST"
    else:
        dil = "UNRESOLVED"
    verdict = {
        "level2": "INVALID" if not valid2 else ("MET" if l2 else "NOT MET"),
        "level1": "INVALID" if not valid1 else ("MET" if l1 else "NOT MET"),
        "dilemma": dil,
        "screen_passed": bool(valid2 and l2 and dil == "DILEMMA"),
        "I2_p": p_I2, "M2_keeps_down": m2, "C_p": p_CW, "C_takeover": cw, "I1a_p": p_I1a, "I1a_above_1_over_N": above,
        "I1b_p": p_I1b, "M1_keeps_down_rare": m1, "rho": {a: tr[a]["rho"] for a in TRIAL_ARMS},
    }
    validity = {"V1": {a: v1(a) for a in TRIAL_ARMS}, "V2": {a: v2(a) for a in ("D_N", "D_NW", "R_N")},
                "V3_W_extinct_common": w_ext, "V4_life": {a: v_life(a) for a in LIFE_ARMS},
                "V5_neutral_every_pair_equal": v5}
    maint = {}
    for (arm, start), rs in sorted(mt.items()):
        live = [r for r in rs if not r["extinct"]]
        maint[f"{arm}_{start}"] = {
            "keeps_down": sum(keeps_down(r) for r in rs), "takeover": sum(takeover(r) for r in rs),
            "extinct": len(rs) - len(live),
            "d_long_mean": float(np.mean([r["d_long"] for r in live])) if live else None,
            "d_end_mean": float(np.mean([r["d_end"] for r in live])) if live else None,
            "pop_long_mean": float(np.mean([r["pop_long"] for r in live])) if live else None,
            "births_per_step": float(np.mean([r["births_per_step"] for r in rs]))}
    return {"verdict": verdict, "validity": validity, "trials": tr, "maintenance": maint, "lifetime": life}


def tasks() -> list[tuple]:
    t = [("trial", a, b) for a in TRIAL_ARMS for b in range(N_BURNIN)]
    t += [("maint", a, st, s) for a, (_, _, starts) in MAINT_ARMS.items() for st in starts for s in range(M_SEEDS)]
    t += [("life", a, b) for a in LIFE_ARMS for b in range(N_BURNIN)]
    return t


def _one(task):
    kind, *rest = task
    return {"trial": trial_task, "maint": maint_task, "life": life_task}[kind](tuple(rest))


def run(out: Path, workers: int = WORKERS, budget_h: float = 10.0) -> dict:
    out.mkdir(parents=True, exist_ok=False)
    todo = tasks()
    random.Random(2).shuffle(todo)
    (out / "meta.json").write_text(json.dumps({"started": time.strftime("%Y-%m-%d %H:%M:%S"), "n_tasks": len(todo),
                                               "workers": workers, "python": sys.version}, indent=1))
    results = []
    t0 = time.time()
    with Pool(workers) as pool, open(out / "partial.jsonl", "w") as fh:
        it = pool.imap_unordered(_one, todo, chunksize=1)
        for i in range(1, len(todo) + 1):
            left = budget_h * 3600 - (time.time() - t0)
            try:
                r = it.next(timeout=max(left, 0.001))
            except mp.TimeoutError:
                pool.terminate()
                (out / "KILLED.txt").write_text(f"over the {budget_h} h budget after {i - 1} tasks\n")
                sys.exit(2)
            fh.write(json.dumps({k: v for k, v in r.items() if k != "series"}) + "\n")
            fh.flush()
            results.append(r)
            if i % 25 == 0:
                print(f"{i}/{len(todo)} tasks, {(time.time() - t0) / 60:.1f} min", flush=True)
    (out / "maintenance_series.json").write_text(json.dumps(
        {f"{r['arm']}_{r['start']}_s{r['seed']}": r.pop("series") for r in results if r["kind"] == "maint"}))
    (out / "results.json").write_text(json.dumps(results))
    v = judge(results)
    v["minutes"] = (time.time() - t0) / 60
    (out / "verdict.json").write_text(json.dumps(v, indent=1))
    (out / "partial.jsonl").unlink()
    print(json.dumps({"verdict": v["verdict"], "validity": v["validity"]}, indent=1))
    return v


def smoke(out: Path) -> None:
    """Tiny run of every task kind (not the registered batch)."""
    global BURNIN_STEPS, N_TRIALS, HORIZON, M_STEPS, L_CAP
    BURNIN_STEPS, N_TRIALS, HORIZON, M_STEPS, L_CAP = 2000, 2, 3000, 3000, 3000
    t0 = time.time()
    rs = [_one(t) for t in [("trial", "D_P", 0), ("maint", "M_P", "common", 0), ("life", "L_D_P", 0),
                            ("life", "L_D_N", 0)]]
    print(f"smoke {time.time() - t0:.1f} s", [(r["kind"], r.get("trials", r.get("d_long"))) for r in rs])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=WORKERS)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    if a.smoke:
        smoke(a.out)
    else:
        run(a.out, a.workers)
