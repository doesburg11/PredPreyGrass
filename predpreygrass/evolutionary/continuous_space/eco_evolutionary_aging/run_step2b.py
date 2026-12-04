"""Step 2b theory screen (DESIGN.md): the step-1 toy with PPG's measured
population sizes and mortality, predators (PRED) vs prey (PREY).

    python -m predpreygrass.evolutionary.continuous_space.eco_evolutionary_aging.run_step2b run OUT [--mu 1e-4] [--workers 8]
    python -m predpreygrass.evolutionary.continuous_space.eco_evolutionary_aging.run_step2b analyze OUT [--mu 1e-4]
"""

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from predpreygrass.evolutionary.continuous_space.eco_evolutionary_aging import minimal_sim as ms
from predpreygrass.evolutionary.continuous_space.eco_evolutionary_aging.run_step1 import run_summary

SEEDS = tuple(range(8))
COMMON = dict(
    steps=2_000_000,
    burn_in=1_000_000,
    newborn_window=200_000,
    extrinsic="uniform",
    regulation="births",
    birth_prob=0.1,
    maturity_age=5,
    n_genes=2000,
    max_hazard=0.02,
    control_fraction=0.1,
)
ARMS = {
    "PRED": dict(K=11, m=0.0017, max_activation_age=6000, age_log_max=8000),
    "PREY": dict(K=24, m=0.010, max_activation_age=1500, age_log_max=3000),
}
BINS = {"PRED": 150, "PREY": 40}
# "asex": step 2b; "sex": step 2b-sex (DESIGN.md). Only "sex" sets
# reproduction, so step-2b results keep matching their saved configs.
DESIGNS = {"asex": {}, "sex": {"reproduction": "sexual"}, "pool": {}}
# step 2b-pool: all 8 islands fully mixed (8 x the step-2b K).
POOL_K = {"PRED": 88, "PREY": 192}


def expected_config(arm, seed, mu, overrides=None, design="asex"):
    if design in ("sex", "pool") and mu != 1e-4:
        raise ValueError(f"step 2b-{design} is registered at mu = 1e-4 only")
    arm_settings = dict(ARMS[arm], **({"K": POOL_K[arm]} if design == "pool" else {}))
    return dict(COMMON, **arm_settings, **DESIGNS[design], mu=mu, seed=seed, arch_seed=seed, **(overrides or {}))


def run_path(out, arm, seed):
    return Path(out) / f"{arm}_s{seed}.npz"


def _check(result, arm, seed, mu, overrides=None, design="asex"):
    want = expected_config(arm, seed, mu, overrides, design)
    if design in ("asex", "pool") and result["config"].get("reproduction", "asexual") != "asexual":
        raise ValueError(f"{arm} seed {seed}: not an asexual run")
    have = result["config"]
    bad = {k: (have.get(k), v) for k, v in want.items() if have.get(k) != v}
    if bad:
        raise ValueError(f"{arm} seed {seed}: saved config differs from the registered one: {bad}")


def _run_one(job):
    out, arm, seed, mu, overrides, design = job
    path = run_path(out, arm, seed)
    if path.exists():
        _check(ms.load_result(path), arm, seed, mu, overrides, design)
        return str(path), "skipped"
    result = ms.simulate(ms.SimConfig(**expected_config(arm, seed, mu, overrides, design)))
    tmp = path.with_name(path.stem + ".tmp.npz")
    ms.save_result(result, tmp)
    tmp.replace(path)
    return str(path), "done"


def run(out, mu, workers, overrides=None, design="asex"):
    Path(out).mkdir(parents=True, exist_ok=True)
    jobs = [(str(out), arm, seed, mu, overrides, design) for seed in SEEDS for arm in ARMS]
    with ProcessPoolExecutor(workers) as pool:
        for path, status in pool.map(_run_one, jobs):
            print(status, path, flush=True)


def _pair(pred, prey):
    """(b) for one seed: prey earlier than predators. Invalid endpoint: not
    met. A missing A50 on a valid endpoint is right-censored (beyond the
    range): a finite A50 counts as earlier, two censored ones as not met."""
    if not (pred["endpoint_valid"] and prey["endpoint_valid"]):
        return False
    a_pred = np.inf if pred["A50"] is None else pred["A50"]
    a_prey = np.inf if prey["A50"] is None else prey["A50"]
    if np.isinf(a_pred) and np.isinf(a_prey):
        return False
    return bool(a_prey < a_pred)


def evaluate(summaries):
    """The registered pass rule (a)-(c). summaries: {arm: {seed: summary}}.
    (c) is computed whenever every endpoint is valid with a finite A50,
    whatever the Spearman tests say. The mu = 1e-3 repeat is allowed only
    when (a) fails while (b) and (c) are both met."""
    a_runs = {
        f"{arm}_s{seed}": bool(
            s["endpoint_valid"] and s["A50"] is not None and s["spearman_rho"] > 0 and s["spearman_p"] < 0.01
        )
        for arm in ARMS
        for seed, s in summaries[arm].items()
    }
    a = all(a_runs.values())
    pairs = {seed: _pair(summaries["PRED"][seed], summaries["PREY"][seed]) for seed in SEEDS}
    b = all(pairs.values())
    finite = all(summaries[arm][s]["endpoint_valid"] and summaries[arm][s]["A50"] is not None for arm in ARMS for s in SEEDS)
    c, detail = None, None
    if finite:
        pred = np.array([summaries["PRED"][s]["A50"] for s in SEEDS])
        prey = np.array([summaries["PREY"][s]["A50"] for s in SEEDS])
        sd = max(pred.std(ddof=1), prey.std(ddof=1))
        diff = pred.mean() - prey.mean()
        c = bool(sd < 0.5 * diff)
        detail = {"pred_mean": pred.mean(), "prey_mean": prey.mean(), "pred_sd": pred.std(ddof=1), "prey_sd": prey.std(ddof=1), "max_sd": sd, "half_diff": 0.5 * diff}
    return {
        "a_valid_pattern": {"met": a, "per_run": a_runs},
        "b_prey_earlier": {"met": b, "per_seed": pairs},
        "c_separation": {"met": c, "detail": detail, "note": "" if finite else "not evaluable: an A50 is missing or an endpoint invalid"},
        "pass": bool(a and b and c),
        "repeat_at_mu_1e-3_allowed": bool(not a and b and c is True),
    }


def analyze(out, mu, overrides=None, design="asex"):
    out = Path(out)
    results, summaries = {}, {}
    for arm in ARMS:
        summaries[arm] = {}
        for seed in SEEDS:
            r = ms.load_result(run_path(out, arm, seed))
            _check(r, arm, seed, mu, overrides, design)
            results[(arm, seed)] = r
            summaries[arm][seed] = run_summary(r, BINS[arm])
    verdict = evaluate(summaries)
    if design in ("sex", "pool"):
        verdict["repeat_at_mu_1e-3_allowed"] = False  # no repeat registered
    for arm in ARMS:
        for seed in SEEDS:
            t = summaries[arm][seed]["deaths_by_cause"]
            n = sum(t.values())
            summaries[arm][seed]["senescence_share"] = t["senescence"] / n if n else None
    arms = {
        arm: {
            key: [summaries[arm][s][key] for s in SEEDS]
            for key in ("A50", "spearman_rho", "spearman_p", "first_bin_ratio", "control_mean_freq", "senescence_share", "mean_age_at_death", "final_mean_generation", "extinct_at")
        }
        for arm in ARMS
    }
    payload = {"design": design, "mu": mu, "verdict": verdict, "arms": arms, "runs": {arm: {str(s): summaries[arm][s] for s in SEEDS} for arm in ARMS}}
    (out / "summary.json").write_text(json.dumps(payload, indent=2, default=float) + "\n")
    _plot(out, results, summaries)
    print(json.dumps({"mu": mu, "verdict": verdict, "arms": arms}, indent=2, default=float))


def _plot(out, results, summaries):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for ax, arm, color in ((axes[0], "PRED", "tab:red"), (axes[1], "PREY", "tab:blue")):
        for seed in SEEDS:
            s = summaries[arm][seed]
            ax.plot(s["bin_centres"], s["ratios"], color=color, alpha=0.5, lw=1)
        ax.axhline(0.5, color="k", ls=":", lw=0.8)
        ax.axhline(1.0, color="k", lw=0.5)
        ax.set_title(f"{arm}: hazard-gene / control newborn frequency (8 islands)")
        ax.set_xlabel("activation age (decisions)")
    axes[0].set_ylabel("ratio")
    fig.tight_layout()
    fig.savefig(out / "step2b_screen.png", dpi=120)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("command", choices=("run", "analyze"))
    parser.add_argument("out")
    parser.add_argument("--mu", type=float, default=1e-4)
    parser.add_argument("--design", choices=tuple(DESIGNS), default="asex")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--steps", type=int, default=None, help="smoke test only (not the registered screen)")
    args = parser.parse_args()
    overrides = None
    if args.steps is not None:
        overrides = dict(steps=args.steps, burn_in=args.steps // 2, newborn_window=args.steps // 10)
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(name, "1")
    if args.command == "run":
        run(args.out, args.mu, args.workers, overrides, args.design)
    else:
        analyze(args.out, args.mu, overrides, args.design)


if __name__ == "__main__":
    main()
