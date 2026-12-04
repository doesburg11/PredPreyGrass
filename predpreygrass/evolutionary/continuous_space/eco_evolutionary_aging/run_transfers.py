"""Step T1 runner: OFF pilot and the theory screen (TRANSFERS_PREREG_DRAFT.md).

    python -m predpreygrass.evolutionary.continuous_space.eco_evolutionary_aging.run_transfers \\
        pilot results/transfers/pilot [--workers 2]
    python -m predpreygrass.evolutionary.continuous_space.eco_evolutionary_aging.run_transfers \\
        screen results/transfers/pilot

The pilot uses seeds 100 and 101 (never the registered seeds 0-7); its data
serve the screen only, never a verdict.
"""

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from predpreygrass.evolutionary.continuous_space.eco_evolutionary_aging.transfer_sim import (
    ARMS,
    TransferConfig,
    fertility,
    post_fertility_survival,
    simulate,
)

PILOT_SEEDS = (100, 101)
GRID_DURATION = (20, 50, 100)
GRID_COST = (0.001, 0.002, 0.005)
ARM_SCHEDULE = {"KIN": "STOP", "KIN_G": "GRADUAL", "NO_STOP": "NONE"}


def _pilot_one(task):
    out, seed = task
    r = simulate(TransferConfig(arm="OFF", seed=seed))
    arrays = {k: r[k] for k in ("at_risk", "deaths", "culls", "parentage", "giver_age_hist", "recipient_age_hist")}
    arrays.update({f"block_{k}": v for k, v in r["blocks"].items()})
    np.savez_compressed(Path(out) / f"pilot_s{seed}.npz", **arrays)
    meta = {k: r[k] for k in ("config", "extinct_at", "relatedness", "old_with_desc", "old_total", "tl_final")}
    (Path(out) / f"pilot_s{seed}.json").write_text(json.dumps(meta, indent=2) + "\n")
    return seed


def pilot(out, workers):
    Path(out).mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(workers) as pool:
        for seed in pool.map(_pilot_one, [(out, s) for s in PILOT_SEEDS]):
            print(f"pilot seed {seed} done", flush=True)


def life_table(at_risk, deaths):
    """l(x) from per-age at-risk and death counts (culls censor: they leave
    the risk set without counting as deaths)."""
    q = np.divide(deaths, at_risk, out=np.zeros(len(at_risk)), where=at_risk > 0)
    return np.concatenate([[1.0], np.cumprod(1 - q)[1:]])


def screen_values(pilots, cfg):
    """All screen quantities from the pooled pilot runs (dicts with arrays
    and meta). Returns a dict; pure function for testing.

    Ages: L[x] = probability of surviving through age x. Births and transfers
    in a step at age x happen only to animals alive at its start, so given
    alive at the end of age a their weight is L[x-1] / L[a]. Parentage per
    step is rho * fertility(x), rho estimated from the pilot below help_age
    per pre-death at-risk step. B and C are averaged over the pilot's age
    distributions of eligible recipients and of givers (old animals with an
    eligible descendant)."""
    at_risk = sum(p["at_risk"] for p in pilots)
    deaths = sum(p["deaths"] for p in pilots)
    parentage = sum(p["parentage"] for p in pilots)
    giver_w = sum(np.asarray(p["giver_age_hist"], dtype=float) for p in pilots)
    rec_w = sum(np.asarray(p["recipient_age_hist"], dtype=float) for p in pilots)
    rel = {k: sum(p["relatedness"][k] for p in pilots) for k in pilots[0]["relatedness"]}
    old_total = sum(p["old_total"] for p in pilots)
    if rel["desc_den"] <= 0 or rel["local_den"] <= 0 or old_total == 0 or giver_w.sum() == 0 or rec_w.sum() == 0:
        return {"evaluable": False, "pass": False, "reason": "no relatedness pairs or no old animals with descendants"}
    r_desc = rel["desc_num"] / rel["desc_den"]
    r_local = rel["local_num"] / rel["local_den"]
    if r_local >= 1:
        return {"evaluable": False, "pass": False, "reason": "local relatedness >= 1"}
    r_eff = (r_desc - r_local) / (1 - r_local)
    f_desc = sum(p["old_with_desc"] for p in pilots) / old_total

    ages = np.arange(len(at_risk))
    L = life_table(at_risk, deaths)
    L_start = np.concatenate([[1.0], L[:-1]])  # alive at the start of age x

    def ahead(a, per_age):
        """Expected sum of per_age over steps at ages > a, given alive after age a."""
        if L[a] <= 0:
            return 0.0
        return float((L_start[a + 1 :] * per_age[a + 1 :]).sum() / L[a])

    young = (ages >= cfg.maturity_age) & (ages < cfg.help_age) & (at_risk > 0)
    fert_stop = fertility(ages, "STOP", cfg)
    rho = float(parentage[young].sum() / (at_risk[young] * fert_stop[young]).sum())
    ones = np.ones(len(L))
    giver_ages = np.flatnonzero(giver_w)
    rec_ages = np.flatnonzero(rec_w)
    T = np.array([cfg.give_prob * f_desc * ahead(g, ones) for g in giver_ages])
    per_arm = {}
    for arm, sched in ARM_SCHEDULE.items():
        rate = rho * fertility(ages, sched, cfg)
        rec_value = float(np.average([ahead(a, rate) for a in rec_ages], weights=rec_w[rec_ages]))
        own = np.array([ahead(g, rate) for g in giver_ages])
        per_arm[arm] = {"recipient_remaining_parentage": rec_value, "own": own}

    grid = []
    for D in GRID_DURATION:
        dS = (1 - cfg.m / 2) ** D - (1 - cfg.m) ** D
        for c in GRID_COST:
            ratios, Bs = {}, {}
            for arm in ARM_SCHEDULE:
                B = dS * per_arm[arm]["recipient_remaining_parentage"]
                C = c * float(np.average(r_eff * B * T + per_arm[arm]["own"], weights=giver_w[giver_ages]))
                Bs[arm] = B
                if r_eff <= 0 or B <= 0:
                    ratios[arm] = 0.0
                else:
                    ratios[arm] = float("inf") if C <= 0 else r_eff * B / C
            ratios["SHUFFLED"] = 0.0  # recipients as related as local competitors: r_eff = 0
            grid.append({"duration": D, "cost": c, "B": Bs, "ratios": ratios})
    finite = [g for g in grid if np.isfinite(g["ratios"]["KIN"]) and g["ratios"]["KIN"] >= 2]
    chosen = max(finite, key=lambda g: (g["ratios"]["KIN"], -g["cost"])) if finite else None
    result = {
        "evaluable": True,
        "r_desc": r_desc,
        "r_local": r_local,
        "r_eff": r_eff,
        "desc_pairs": rel["desc_pairs"],
        "local_pairs": rel["local_pairs"],
        "share_old_with_descendant": f_desc,
        "mean_future_transfer_opportunities": float(np.average(T, weights=giver_w[giver_ages])),
        "rho_parentage_per_fertile_step": rho,
        "recipient_remaining_parentage": {a: v["recipient_remaining_parentage"] for a, v in per_arm.items()},
        "giver_own_remaining_parentage": {a: float(np.average(v["own"], weights=giver_w[giver_ages])) for a, v in per_arm.items()},
        "grid": grid,
        "pass": chosen is not None,
        "chosen": chosen,
    }
    if chosen:
        k = chosen["ratios"]
        result["factor_KIN_over_KIN_G"] = k["KIN"] / k["KIN_G"] if k["KIN_G"] > 0 else float("inf")
        result["factor_KIN_over_NO_STOP"] = k["KIN"] / k["NO_STOP"] if k["NO_STOP"] > 0 else float("inf")
        result["report_to_user_before_running"] = bool(
            result["factor_KIN_over_KIN_G"] < 1.5 or result["factor_KIN_over_NO_STOP"] < 1.5
        )
    return result


REL_KEYS = ("desc_num", "desc_den", "desc_pairs", "local_num", "local_den", "local_pairs")
EARLY_MIN_L = 0.10  # early phase: blocks from step 0 while at least 10% of newborns reach help_age


def early_phase(pilot, cfg):
    """Pilot restricted to its early phase (option 1, the race from the
    start): the consecutive blocks from step 0 in which the life-table share
    reaching help_age is at least EARLY_MIN_L. Returns (pilot dict in the
    aggregate format, number of blocks used, per-block shares)."""
    shares = []
    for at_risk, deaths in zip(pilot["block_at_risk"], pilot["block_deaths"]):
        # Period life-table survival through help_age; a block qualifies only
        # with a risk set at every age 0..help_age (no implied zero mortality).
        covered = bool((at_risk[: cfg.help_age + 1] > 0).all())
        shares.append(float(life_table(at_risk, deaths)[cfg.help_age]) if covered else 0.0)
    n = 0
    while n < len(shares) and shares[n] >= EARLY_MIN_L:
        n += 1
    sl = slice(0, n)
    early = {
        "at_risk": pilot["block_at_risk"][sl].sum(axis=0),
        "deaths": pilot["block_deaths"][sl].sum(axis=0),
        "parentage": pilot["block_parentage"][sl].sum(axis=0),
        "giver_age_hist": pilot["block_giver_age_hist"][sl].sum(axis=0),
        "recipient_age_hist": pilot["block_recipient_age_hist"][sl].sum(axis=0),
        "old_with_desc": int(pilot["block_old"][sl, 0].sum()),
        "old_total": int(pilot["block_old"][sl, 1].sum()),
        "relatedness": dict(zip(REL_KEYS, pilot["block_relatedness"][sl].sum(axis=0).tolist())),
    }
    return early, n, shares


def screen(out):
    out = Path(out)
    pilots = []
    for s in PILOT_SEEDS:
        meta = json.loads((out / f"pilot_s{s}.json").read_text())
        arrays = dict(np.load(out / f"pilot_s{s}.npz"))
        pilots.append({**arrays, **meta})
    cfg = TransferConfig(**{k: v for k, v in pilots[0]["config"].items() if k != "futility_window"})
    early, used = [], {}
    for s, p in zip(PILOT_SEEDS, pilots):
        e, n, shares = early_phase(p, cfg)
        used[s] = {"blocks": n, "block_size": cfg.block_size, "share_reaching_help_age": shares}
        used[s]["extinct_at"] = p["extinct_at"]
        if n:
            early.append(e)
    if len(early) < len(PILOT_SEEDS):
        res = {"evaluable": False, "pass": False, "reason": "a pilot seed has no early phase with old animals", "early_phase": used}
        (out / "screen.json").write_text(json.dumps(res, indent=2) + "\n")
        raise SystemExit(res["reason"])
    res = screen_values(early, cfg)
    res["early_phase"] = used
    if not res["evaluable"]:
        (out / "screen.json").write_text(json.dumps(res, indent=2) + "\n")
        raise SystemExit(f"screen not evaluable: {res['reason']}")
    (out / "screen.json").write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps({k: v for k, v in res.items() if k != "grid"}, indent=2))


MAIN_SEEDS = tuple(range(8))
CHOSEN = {"benefit_duration": 20, "cost": 0.001}  # theory screen 2026-12-04 (tie in duration -> shorter)
MIN_DIFF = {"H1": ("KIN", "OFF", 0.10), "H2": ("KIN", "SHUFFLED", 0.10), "H5": ("KIN", "KIN_G", 0.05), "H3": ("KIN", "NO_STOP", 0.05)}


def _main_one(task):
    out, arm, seed = task
    cfg = TransferConfig(arm=arm, seed=seed, **CHOSEN)
    r = simulate(cfg)
    pfs = post_fertility_survival(r["newborn_genomes"], r["activation_age"], r["hazard"], cfg.help_age, cfg.L_max - 1)
    b = r["blocks"]
    shares = []
    for at_risk, deaths in zip(b["at_risk"], b["deaths"]):
        covered = bool((at_risk[: cfg.help_age + 1] > 0).all())
        shares.append(float(life_table(at_risk, deaths)[cfg.help_age]) if covered else None)
    res = {
        "arm": arm,
        "seed": seed,
        "config": r["config"],
        "extinct_at": r["extinct_at"],
        "tl_futility": r["tl_futility"],
        "tl_final": r["tl_final"],
        "tl_counts": r["tl_counts"],
        "transfers": r["transfers"],
        "h4_post_fertility_survival_mean": float(pfs.mean()) if len(pfs) else None,
        "h4_newborns": int(len(pfs)),
        "block_tl": [c[0] / c[1] if c[1] else None for c in b["tl"].tolist()],
        "block_share_reaching_help_age": shares,
    }
    (Path(out) / f"{arm}_s{seed}.json").write_text(json.dumps(res) + "\n")
    return arm, seed


def run_main(out, workers):
    Path(out).mkdir(parents=True, exist_ok=True)
    tasks = [(out, arm, s) for s in MAIN_SEEDS for arm in ARMS]
    with ProcessPoolExecutor(workers) as pool:
        for arm, seed in pool.map(_main_one, tasks):
            print(f"{arm} seed {seed} done", flush=True)


def _valid(r, key, alive_until=None):
    """Valid value and no extinction (before step alive_until if given)."""
    v = r.get(key)
    ext = r["extinct_at"]
    alive = ext is None or (alive_until is not None and ext >= alive_until)
    return alive and v is not None and np.isfinite(v)


def compare(runs, a, b, key, min_diff=None, alive_until=None):
    """Paired comparison a > b over MAIN_SEEDS; failed pair: tie, extinction,
    invalid value. Mean difference over valid pairs only."""
    wins, diffs, per_seed = 0, [], {}
    for s in MAIN_SEEDS:
        ra, rb = runs[(a, s)], runs[(b, s)]
        if _valid(ra, key, alive_until) and _valid(rb, key, alive_until):
            d = ra[key] - rb[key]
            diffs.append(d)
            per_seed[s] = d
            wins += d > 0
        else:
            per_seed[s] = None
    mean = float(np.mean(diffs)) if diffs else None
    met = wins >= 7 and mean is not None and (min_diff is None or mean >= min_diff)
    return {"wins": int(wins), "mean_diff": mean, "per_seed_diff": per_seed, "met": bool(met)}


def analyze_main(out):
    out = Path(out)
    runs = {}
    for arm in ARMS:
        for s in MAIN_SEEDS:
            runs[(arm, s)] = json.loads((out / f"{arm}_s{s}.json").read_text())
    for r in runs.values():
        if r["config"]["benefit_duration"] != CHOSEN["benefit_duration"] or r["config"]["cost"] != CHOSEN["cost"]:
            raise SystemExit("run does not use the registered parameters")
    fut = compare(runs, "KIN", "OFF", "tl_futility", alive_until=TransferConfig().futility_window[1])
    res = {"futility": {**fut, "stop": fut["wins"] < 6}}
    if res["futility"]["stop"]:
        res["verdict"] = "futility at halfway (KIN not above OFF in >= 6/8 at 1M); no 2M verdicts"
    else:
        h = {name: compare(runs, a, b, "tl_final", d) for name, (a, b, d) in MIN_DIFF.items()}
        h["H4"] = compare(runs, "KIN", "OFF", "h4_post_fertility_survival_mean")
        res["hypotheses"] = h
        res["main_met"] = h["H1"]["met"] and h["H2"]["met"]
        res["interpretable"] = {k: (h[k]["met"] if res["main_met"] else None) for k in ("H3", "H4", "H5")}
    res["descriptive"] = {
        arm: {
            "tl_final": [runs[(arm, s)]["tl_final"] for s in MAIN_SEEDS],
            "tl_futility": [runs[(arm, s)]["tl_futility"] for s in MAIN_SEEDS],
            "h4": [runs[(arm, s)]["h4_post_fertility_survival_mean"] for s in MAIN_SEEDS],
            "extinct": [s for s in MAIN_SEEDS if runs[(arm, s)]["extinct_at"] is not None],
            "transfers_given_mean": float(np.mean([runs[(arm, s)]["transfers"]["given"] for s in MAIN_SEEDS])),
            "block_tl_mean": np.nanmean(np.array([[np.nan if x is None else x for x in runs[(arm, s)]["block_tl"]] for s in MAIN_SEEDS]), axis=0).tolist(),
            "block_share_600_mean": np.nanmean(np.array([[np.nan if x is None else x for x in runs[(arm, s)]["block_share_reaching_help_age"]] for s in MAIN_SEEDS]), axis=0).tolist(),
        }
        for arm in ARMS
    }
    (out / "summary.json").write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps({k: v for k, v in res.items() if k != "descriptive"}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("pilot")
    p.add_argument("out")
    p.add_argument("--workers", type=int, default=2)
    s = sub.add_parser("screen")
    s.add_argument("out")
    m = sub.add_parser("run")
    m.add_argument("out")
    m.add_argument("--workers", type=int, default=16)
    a = sub.add_parser("analyze")
    a.add_argument("out")
    args = parser.parse_args()
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(name, "1")
    if args.command == "pilot":
        pilot(args.out, args.workers)
    elif args.command == "screen":
        screen(args.out)
    elif args.command == "run":
        run_main(args.out, args.workers)
    else:
        analyze_main(args.out)


if __name__ == "__main__":
    main()
