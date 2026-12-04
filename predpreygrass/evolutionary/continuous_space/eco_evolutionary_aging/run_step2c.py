"""Step 2c runner: toy gate and PPG runs, plus the registered pass rule
(STEP2C_PREREG_DRAFT.md).

    python -m ...eco_evolutionary_aging.run_step2c gate results/step2c/gate [--workers 8]
    python -m ...eco_evolutionary_aging.run_step2c analyze-gate results/step2c/gate
"""

import argparse
import json
import os
from dataclasses import asdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from predpreygrass.evolutionary.continuous_space.eco_evolutionary_aging import minimal_sim as ms
from predpreygrass.evolutionary.continuous_space.eco_evolutionary_aging.island_sim import IslandConfig, simulate as island_simulate
from predpreygrass.evolutionary.continuous_space.eco_evolutionary_aging.run_step1 import run_summary
from predpreygrass.evolutionary.continuous_space.eco_evolutionary_aging.run_step2b import _pair

BIN = 40
SEEDS = (0, 1, 2, 3)
DECISIONS = 2_000_000  # per island; smoke test 2026-12-04: 8.9 s/episode, ~1250 decisions/episode -> ~1600 episodes, ~4 h
GATE_ARMS = {
    # step-2e demography, 2c genome architecture (common 0-2000)
    "PRED": dict(K=13, founders=6, m=0.0017),
    "PREY": dict(K=34, founders=8, m=0.010),
}
GATE_COMMON = dict(migration=0.25, max_activation_age=2000, age_log_max=3000, steps=2_000_000, burn_in=1_000_000, newborn_window=400_000)


def gate_config(arm, seed):
    return IslandConfig(seed=seed, **GATE_ARMS[arm], **GATE_COMMON)


def _gate_one(job):
    out, arm, seed = job
    path = Path(out) / f"{arm}_s{seed}.npz"
    result = island_simulate(gate_config(arm, seed))
    ms.save_result(result, path)
    return str(path)


def run_gate(out, workers):
    Path(out).mkdir(parents=True, exist_ok=True)
    jobs = [(out, arm, s) for s in SEEDS for arm in GATE_ARMS]
    with Pool(workers) as pool:
        for path in pool.imap_unordered(_gate_one, jobs):
            print("done", path, flush=True)


def evaluate_2c(summaries, seeds=SEEDS):
    """The 2c pass rule. summaries: {"PRED"/"PREY": {seed: run_summary}}.
    a: every run and species valid endpoint, finite A50, first-bin ratio
    < 0.25, Spearman rho > 0 with p < 0.01; b: prey earlier in every seed
    (run_step2b._pair); c: max SD < half the mean difference."""
    per = {}
    for arm in ("PRED", "PREY"):
        for s in seeds:
            x = summaries[arm].get(s)
            per[f"{arm}_s{s}"] = bool(
                x is not None
                and x["endpoint_valid"]
                and x["A50"] is not None
                and np.isfinite(x["A50"])
                and np.isfinite(x["first_bin_ratio"])
                and x["first_bin_ratio"] < 0.25
                and x["spearman_rho"] > 0
                and x["spearman_p"] < 0.01
            )
    a = all(per.values())
    pairs = {s: bool(summaries["PRED"].get(s) and summaries["PREY"].get(s) and _pair(summaries["PRED"][s], summaries["PREY"][s])) for s in seeds}
    b = all(pairs.values())
    c, detail = None, None
    finite = all(summaries[arm].get(s) and summaries[arm][s]["endpoint_valid"] and summaries[arm][s]["A50"] is not None and np.isfinite(summaries[arm][s]["A50"]) for arm in ("PRED", "PREY") for s in seeds)
    if finite:
        pred = np.array([summaries["PRED"][s]["A50"] for s in seeds])
        prey = np.array([summaries["PREY"][s]["A50"] for s in seeds])
        sd = max(pred.std(ddof=1), prey.std(ddof=1))
        diff = pred.mean() - prey.mean()
        c = bool(sd < 0.5 * diff)
        detail = {"pred_mean": float(pred.mean()), "prey_mean": float(prey.mean()), "max_sd": float(sd), "half_diff": float(0.5 * diff)}
    return {"a": {"met": a, "per_run": per}, "b": {"met": b, "per_seed": pairs}, "c": {"met": c, "detail": detail}, "pass": bool(a and b and c)}


def analyze_gate(out):
    out = Path(out)
    summaries = {arm: {} for arm in GATE_ARMS}
    for arm in GATE_ARMS:
        for s in SEEDS:
            r = ms.load_result(out / f"{arm}_s{s}.npz")
            if r["config"] != asdict(gate_config(arm, s)):
                raise SystemExit(f"{arm} s{s}: config differs from the gate config")
            summaries[arm][s] = run_summary(r, BIN)
    verdict = evaluate_2c(summaries)
    slim = {arm: {s: {k: summaries[arm][s][k] for k in ("A50", "spearman_rho", "spearman_p", "first_bin_ratio", "endpoint_valid", "extinct_at")} for s in SEEDS} for arm in GATE_ARMS}
    res = {"verdict": verdict, "runs": slim}
    (out / "summary.json").write_text(json.dumps(res, indent=2, default=float) + "\n")
    print(json.dumps(res, indent=2, default=float))


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    g = sub.add_parser("gate")
    g.add_argument("out")
    g.add_argument("--workers", type=int, default=8)
    a = sub.add_parser("analyze-gate")
    a.add_argument("out")
    args = parser.parse_args()
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(name, "1")
    if args.command == "gate":
        run_gate(args.out, args.workers)
    else:
        analyze_gate(args.out)


if __name__ == "__main__":
    main()
