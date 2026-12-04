"""Step 2e screen (DESIGN.md): the island-and-episode toy (island_sim.py),
PRED vs PREY at migration d in {0.25, 1.0}, scored with step 2b's pass rule.

    python -m predpreygrass.evolutionary.continuous_space.eco_evolutionary_aging.run_step2e run OUT [--workers 12]
    python -m predpreygrass.evolutionary.continuous_space.eco_evolutionary_aging.run_step2e analyze OUT
"""

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from predpreygrass.evolutionary.continuous_space.eco_evolutionary_aging import island_sim as isim
from predpreygrass.evolutionary.continuous_space.eco_evolutionary_aging import minimal_sim as ms
from predpreygrass.evolutionary.continuous_space.eco_evolutionary_aging.run_step1 import run_summary
from predpreygrass.evolutionary.continuous_space.eco_evolutionary_aging.run_step2b import BINS, SEEDS, evaluate

MIGRATION = (0.25, 1.0)
COMMON = dict(n_islands=8, episode_length=1243, birth_prob=0.1, maturity_age=5, steps=2_000_000, burn_in=1_000_000,
              newborn_window=200_000, n_genes=2000, max_hazard=0.02, control_fraction=0.1, mu=1e-4, snapshot_every=20_000)
ARMS = {
    "PRED": dict(K=13, founders=6, m=0.0017, max_activation_age=6000, age_log_max=8000),
    "PREY": dict(K=34, founders=8, m=0.010, max_activation_age=1500, age_log_max=3000),
}


def expected_config(arm, seed, d, overrides=None):
    if d not in MIGRATION:
        raise ValueError(f"step 2e is registered at migration {MIGRATION} only")
    return dict(COMMON, **ARMS[arm], migration=d, seed=seed, arch_seed=seed, **(overrides or {}))


def run_path(out, arm, seed, d):
    return Path(out) / f"d{d}" / f"{arm}_s{seed}.npz"


def _check(result, arm, seed, d, overrides=None):
    want = expected_config(arm, seed, d, overrides)
    have = result["config"]
    bad = {k: (have.get(k), v) for k, v in want.items() if have.get(k) != v}
    if bad:
        raise ValueError(f"{arm} seed {seed} d {d}: saved config differs from the registered one: {bad}")


def _run_one(job):
    out, arm, seed, d, overrides = job
    path = run_path(out, arm, seed, d)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        _check(ms.load_result(path), arm, seed, d, overrides)
        return str(path), "skipped"
    result = isim.simulate(isim.IslandConfig(**expected_config(arm, seed, d, overrides)))
    tmp = path.with_name(path.stem + ".tmp.npz")
    ms.save_result(result, tmp)
    tmp.replace(path)
    return str(path), "done"


def run(out, workers, overrides=None):
    # Slowest (PREY) first so the pool finishes evenly.
    jobs = [(str(out), arm, seed, d, overrides) for arm in ("PREY", "PRED") for d in MIGRATION for seed in SEEDS]
    with ProcessPoolExecutor(workers) as pool:
        for path, status in pool.map(_run_one, jobs):
            print(status, path, flush=True)


def analyze(out, overrides=None):
    out = Path(out)
    payload = {"registered": overrides is None, "by_migration": {}}
    for d in MIGRATION:
        summaries = {}
        for arm in ARMS:
            summaries[arm] = {}
            for seed in SEEDS:
                r = ms.load_result(run_path(out, arm, seed, d))
                _check(r, arm, seed, d, overrides)
                s = run_summary(r, BINS[arm])
                t = s["deaths_by_cause"]
                n = sum(t.values())
                s["senescence_share"] = t["senescence"] / n if n else None
                s["reset_share"] = t["density"] / n if n else None
                summaries[arm][seed] = s
        verdict = evaluate(summaries)
        verdict["repeat_at_mu_1e-3_allowed"] = False  # not registered for 2e
        arms = {arm: {key: [summaries[arm][s][key] for s in SEEDS] for key in
                      ("A50", "spearman_rho", "spearman_p", "first_bin_ratio", "control_mean_freq", "senescence_share",
                       "reset_share", "mean_age_at_death", "final_mean_generation", "extinct_at")} for arm in ARMS}
        payload["by_migration"][str(d)] = {"verdict": verdict, "arms": arms,
                                           "runs": {arm: {str(s): summaries[arm][s] for s in SEEDS} for arm in ARMS}}
    passing = [d for d in MIGRATION if payload["by_migration"][str(d)]["verdict"]["pass"]]
    payload["decision"] = {"smallest_passing_migration": min(passing) if passing else None,
                           "step_2c_with_resets": bool(passing) and overrides is None}
    (out / "summary.json").write_text(json.dumps(payload, indent=2, default=float) + "\n")
    brief = {"decision": payload["decision"], **{d: {"pass": v["verdict"]["pass"], "a": v["verdict"]["a_valid_pattern"]["met"],
             "b": v["verdict"]["b_prey_earlier"], "c": v["verdict"]["c_separation"], "arms": v["arms"]}
             for d, v in payload["by_migration"].items()}}
    print(json.dumps(brief, indent=2, default=float))


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("command", choices=("run", "analyze"))
    parser.add_argument("out")
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--steps", type=int, default=None, help="smoke test only (not the registered screen)")
    args = parser.parse_args()
    overrides = None
    if args.steps is not None:
        overrides = dict(steps=args.steps, burn_in=args.steps // 2, newborn_window=args.steps // 10, snapshot_every=max(1, args.steps // 10))
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(name, "1")
    if args.command == "run":
        run(args.out, args.workers, overrides)
    else:
        analyze(args.out, overrides)


if __name__ == "__main__":
    main()
