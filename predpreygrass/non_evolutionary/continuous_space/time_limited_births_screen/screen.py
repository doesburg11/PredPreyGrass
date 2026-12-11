"""Calibration, model check and verdict of RESULTS.md section 1.

    .conda/bin/python -m predpreygrass.non_evolutionary.continuous_space.time_limited_births_screen.screen \\
        calibrate        # step 0 data -> analysis/results/calibration.json
        check            # model check (the registered kill rule) -> check.json
        verdict          # P1-P5, numerical check, reported grid -> verdict.json

Every quantity is defined in RESULTS.md section 1. The Monte Carlo fallback
model is not built: it is registered, and is built only if the main model
fails the check.
"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from predpreygrass.non_evolutionary.continuous_space.time_limited_births_screen.model import Chain, Params
from predpreygrass.non_evolutionary.continuous_space.time_limited_births_screen.step0 import DATA, EPISODES, FIRST_SEED

MODULE = Path(__file__).resolve().parent
RESULTS = MODULE / "analysis" / "results"
H = 4000
GIFT = 2.0
GIVER_MIN, RECEIVER_MAX = 18.0, 6.0
BOOTSTRAP, BOOT_SEED = 200, 0


# --- step 0 data -------------------------------------------------------------


def load_episodes(data_dir=DATA):
    episodes = []
    for seed in range(FIRST_SEED, FIRST_SEED + EPISODES):
        path = Path(data_dir) / f"episode_{seed}.npz"
        with np.load(path) as d:
            episode = {name: d[name] for name in d.files if name != "info"}
            episode["info"] = json.loads(str(d["info"]))
        episodes.append(episode)
    return episodes


def birth_intervals(episode):
    t, pid, birth = episode["t"], episode["pid"], episode["birth"]
    intervals = []
    rows = np.flatnonzero(birth)
    by_pid = {}
    for r in rows:
        by_pid.setdefault(int(pid[r]), []).append(int(t[r]))
    for times in by_pid.values():
        intervals.extend(np.diff(sorted(times)).tolist())
    return intervals


def newborn_references(episodes, horizon=H):
    """Newborns whose episode lasted at least `horizon` steps after their
    birth: the share that starved, births per newborn, and the energies at
    the start of their living steps, all within their first `horizon` steps."""
    followed = excluded = starved = births = 0
    energies = []
    for ep in episodes:
        last = ep["info"]["physics_steps"] - 1  # last recorded step
        for pid, born_t in ep["born"]:
            if last < born_t + horizon:
                excluded += 1
                continue
            rows = (ep["pid"] == pid) & (ep["t"] > born_t) & (ep["t"] <= born_t + horizon)
            followed += 1
            starved += int(ep["starved"][rows].any())
            births += int(ep["birth"][rows].sum())
            energies.append(ep["e_before"][rows])
    energies = np.concatenate(energies) if energies else np.array([])
    return {
        "followed": followed,
        "excluded": excluded,
        "excluded_share": excluded / max(followed + excluded, 1),
        "starved_share": starved / max(followed, 1),
        "births_per_newborn": births / max(followed, 1),
        "energy_quartiles": np.percentile(energies, [25, 50, 75]).tolist() if len(energies) else None,
    }


def calibrate(episodes):
    catch = np.concatenate([ep["catches"] for ep in episodes]) > 0
    offered = np.concatenate([ep["offered"] for ep in episodes])
    cost = np.concatenate([ep["cost"] for ep in episodes])
    births = sum(int(ep["birth"].sum()) for ep in episodes)
    blocked = sum(int(ep["blocked"].sum()) for ep in episodes)
    intervals = [x for ep in episodes for x in birth_intervals(ep)]
    median = float(np.median(intervals))
    return {
        "predator_steps": int(len(cost)),
        "lam": float(catch.mean()),
        "gains": offered[catch].tolist(),
        "gain_mean": float(offered[catch].mean()),
        "m": float(cost.mean()),
        "births": births,
        "blocked": blocked,
        "blocked_share": blocked / max(births + blocked, 1),
        "birth_intervals": len(intervals),
        "median_interval": median,
        "T": int(round(2 * median)),
        "reference": newborn_references(episodes),
        "outcomes": {o: sum(ep["info"]["outcome"] == o for ep in episodes) for o in {ep["info"]["outcome"] for ep in episodes}},
    }


def params_from(cal, dx=0.05, lam_factor=1.0, T_factor=1.0, horizon=H):
    return Params(
        lam=cal["lam"] * lam_factor,
        gains=np.asarray(cal["gains"]),
        m=cal["m"],
        T=int(round(cal["T"] * T_factor)),
        H=horizon,
        dx=dx,
    )


# --- model check ---------------------------------------------------------------


def weighted_quartiles(occupation, energies):
    mass = occupation.sum(axis=0)
    cum = np.cumsum(mass) / mass.sum()
    return [float(energies[np.searchsorted(cum, q)]) for q in (0.25, 0.5, 0.75)]


def model_check(cal, dx=0.05):
    chain = Chain(params_from(cal, dx), "A")
    occupation, starved, births = chain.forward()
    ref = cal["reference"]
    quart = weighted_quartiles(occupation, chain.energies())

    def within(model, observed, factor=1.5):
        if observed == 0:
            return model == 0
        return 1 / factor <= model / observed <= factor

    checks = {
        "starved": within(starved, ref["starved_share"]),
        "births": within(births, ref["births_per_newborn"]),
        "quartiles": all(abs(a - b) <= 2.0 for a, b in zip(quart, ref["energy_quartiles"])),
        "blocked": cal["blocked_share"] < 0.10,
    }
    return {
        "model": {"starved_share": starved, "births_per_newborn": births, "energy_quartiles": quart},
        "observed": {k: ref[k] for k in ("starved_share", "births_per_newborn", "energy_quartiles")},
        "blocked_share": cal["blocked_share"],
        "checks": checks,
        "passed": all(checks.values()),
    }


# --- gifts ---------------------------------------------------------------------


def gift_values(V, chain):
    """c and b of a gift of GIFT energy at every state (rows tau, columns E)."""
    k = chain.index(GIFT)
    N = chain.N
    c = np.full_like(V, np.nan)
    c[:, k:] = V[:, k:] - V[:, : N - k]
    b = np.empty_like(V)
    b[:, : N - k] = V[:, k:] - V[:, : N - k]
    b[:, N - k :] = V[:, N - 1 : N] - V[:, N - k :]
    return c, b


def masks(chain, conditional=True):
    E = chain.energies()[None, :]
    tau = np.arange(chain.rows)[:, None]
    living = np.broadcast_to(E > 0, (chain.rows, chain.N))
    if conditional:
        givers = (E >= GIVER_MIN - 1e-9) & (tau > 0)
        receivers = (E > 0) & (E < RECEIVER_MAX - 1e-9) & (tau >= 0)
    else:
        givers = (E > GIFT + 1e-9) & (tau >= 0)
        receivers = living.copy()
    return living, givers, receivers


def gift_summary(V, occupation, chain, conditional=True):
    c, b = gift_values(V, chain)
    living, givers, receivers = masks(chain, conditional)
    wg, wr = occupation * givers, occupation * receivers
    total = (occupation * living).sum()
    # sum over eligible states only (c is undefined below the gift)
    mean_c = float((wg[givers] * c[givers]).sum() / wg.sum()) if wg.sum() > 0 else float("nan")
    mean_b = float((wr[receivers] * b[receivers]).sum() / wr.sum()) if wr.sum() > 0 else float("nan")
    return {
        "mean_c": mean_c,
        "mean_b": mean_b,
        "bc": mean_b / mean_c if mean_c > 0 else float("inf"),
        "giver_share": float(wg.sum() / total),
        "receiver_share": float(wr.sum() / total),
    }


def solve(params):
    """Values of A and B, occupation of B and of A, and the gift summaries
    of RESULTS.md section 1."""
    a, b = Chain(params, "A"), Chain(params, "B")
    VA, VB = a.backward(), b.backward()
    occB, starvedB, birthsB = b.forward()
    occA, _, _ = a.forward()
    return {
        "params": {"lam": params.lam, "m": params.m, "T": params.T, "H": params.H, "dx": params.dx},
        "B": gift_summary(VB, occB, b),
        "A_with_B_weights": gift_summary(VA, occB, b),
        "A_own_weights": gift_summary(VA, occA, a),
        "B_unconditional": gift_summary(VB, occB, b, conditional=False),
        "B_births_per_newborn": birthsB,
        "B_starved_share": starvedB,
    }


def criteria(result):
    B, A = result["B"], result["A_with_B_weights"]
    return {
        "P1": B["bc"] >= 3,
        "P2": B["bc"] <= 20 and B["mean_c"] >= 0.001,
        "P3": B["giver_share"] >= 0.05 and B["receiver_share"] >= 0.05 and B["mean_b"] >= 0.01,
        "P4": B["bc"] >= 1.5 * A["bc"],
    }


_EPISODES = None


def _load_once():
    global _EPISODES
    _EPISODES = load_episodes()


def _boot_one(args):
    seed, dx = args
    episodes = _EPISODES
    rng = np.random.default_rng(seed)
    pick = rng.integers(0, len(episodes), len(episodes))
    resampled = calibrate([episodes[i] for i in pick])
    b = Chain(params_from(resampled, dx), "B")
    V = b.backward()
    occ, _, _ = b.forward()
    s = gift_summary(V, occ, b)
    return {"bc": s["bc"], "mean_c": s["mean_c"], "T": resampled["T"], "lam": resampled["lam"]}


def bootstrap(workers, dx):
    seeds = np.random.default_rng(BOOT_SEED).integers(0, 2**32, BOOTSTRAP)
    with ProcessPoolExecutor(workers, initializer=_load_once) as pool:
        rows = list(pool.map(_boot_one, [(int(s), dx) for s in seeds]))
    bc = np.array([r["bc"] for r in rows])
    c = np.array([r["mean_c"] for r in rows])
    lo, hi = np.percentile(bc, [2.5, 97.5])
    c_lo = np.percentile(c, 2.5)
    return {
        "bc_2.5": float(lo),
        "bc_97.5": float(hi),
        "mean_c_2.5": float(c_lo),
        "P5": bool(lo >= 3 and hi <= 20 and c_lo >= 0.001),
        "rows": rows,
    }


def _grid_one(args):
    cal, kwargs = args
    return solve(params_from(cal, **kwargs))


def verdict(cal, workers):
    # Numerical check: 0.05 against 0.025, then 0.0125 if needed.
    jobs = [{"dx": 0.05}, {"dx": 0.025}]
    grid = [
        {"lam_factor": 0.5},
        {"lam_factor": 2.0},
        {"T_factor": 0.5},
        {"T_factor": 2.0},
        {"horizon": 2000},
        {"horizon": 8000},
    ]
    with ProcessPoolExecutor(workers) as pool:
        solved = list(pool.map(_grid_one, [(cal, kw) for kw in jobs + grid]))
    coarse, fine = solved[0], solved[1]

    def agree(x, y):
        return abs(x["B"]["bc"] / y["B"]["bc"] - 1) <= 0.05 and abs(x["B"]["mean_c"] - y["B"]["mean_c"]) <= 0.0005

    numerical = {"0.05_vs_0.025": agree(coarse, fine)}
    main, main_dx = fine, 0.025
    if not numerical["0.05_vs_0.025"]:
        finest = solve(params_from(cal, dx=0.0125))
        numerical["0.0125_vs_0.025"] = agree(finest, fine)
        main, main_dx = finest, 0.0125
    numerical["passed"] = any(v for k, v in numerical.items() if k != "passed")
    if not numerical["passed"]:
        return {"outcome": "inconclusive (numerical check)", "numerical": numerical, "main": main}
    crit = criteria(main)
    boot = bootstrap(workers, main_dx)
    crit["P5"] = boot["P5"]
    passed = all(crit.values())
    reported = {
        "bc_at_least_1.5": main["B"]["bc"] >= 1.5,
        "grid": [{"setting": kw, "criteria": criteria(r), "B": r["B"], "A_with_B_weights": r["A_with_B_weights"]} for kw, r in zip(grid, solved[2:])],
    }
    return {
        "outcome": "passed" if passed else "not passed",
        "criteria": crit,
        "main": main,
        "coarse": coarse,
        "numerical": numerical,
        "bootstrap": {k: v for k, v in boot.items() if k != "rows"},
        "bootstrap_rows": boot["rows"],
        "reported": reported,
    }


def _json(obj):
    return json.dumps(obj, indent=1, default=lambda x: x.tolist() if hasattr(x, "tolist") else bool(x) if isinstance(x, np.bool_) else str(x))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["calibrate", "check", "verdict"])
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    RESULTS.mkdir(parents=True, exist_ok=True)
    if args.stage == "calibrate":
        cal = calibrate(load_episodes())
        (RESULTS / "calibration.json").write_text(_json(cal))
        print(_json({k: v for k, v in cal.items() if k != "gains"}))
        return
    cal = json.loads((RESULTS / "calibration.json").read_text())
    if args.stage == "check":
        out = model_check(cal)
        (RESULTS / "check.json").write_text(_json(out))
        print(_json(out))
        return
    check = json.loads((RESULTS / "check.json").read_text())
    if not check["passed"]:
        raise SystemExit("model check failed: the registered fallback must be built and checked first")
    out = verdict(cal, args.workers)
    (RESULTS / "verdict.json").write_text(_json(out))
    print(_json({k: v for k, v in out.items() if k not in ("bootstrap_rows",)}))


if __name__ == "__main__":
    main()
