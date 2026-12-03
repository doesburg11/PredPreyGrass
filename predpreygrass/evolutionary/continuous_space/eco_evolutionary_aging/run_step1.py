"""Step 1 and step 1b main runs and tests (DESIGN.md, pre-registered).

    python -m predpreygrass.evolutionary.continuous_space.eco_evolutionary_aging.run_step1 run OUT --design 1b --workers 8
    python -m predpreygrass.evolutionary.continuous_space.eco_evolutionary_aging.run_step1 analyze OUT --design 1b

Design "1": the original step 1 (activation ages 0-400, six arms). Design
"1b": the re-run with activation ages 0-1600 (U and D arms only; T4 is not
re-tested).

`run` skips runs whose .npz already exists. Each worker is single-threaded
(BLAS threads pinned to 1 before numpy loads).
"""

import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse  # noqa: E402
import json  # noqa: E402
from dataclasses import asdict  # noqa: E402
from multiprocessing import Pool  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

from . import minimal_sim as ms  # noqa: E402

SEEDS = (0, 1, 2, 3, 4)
COMMON = dict(steps=400_000, burn_in=200_000)
ARMS_1 = {
    "U_low": dict(extrinsic="uniform", m=0.005, regulation="births", birth_prob=0.1),
    "U_high": dict(extrinsic="uniform", m=0.02, regulation="births", birth_prob=0.1),
    "D_low": dict(extrinsic="uniform", m=0.005, regulation="deaths", birth_prob=0.05),
    "D_high": dict(extrinsic="uniform", m=0.02, regulation="deaths", birth_prob=0.05),
    "C_high": dict(extrinsic="condition", m=0.02, regulation="births", birth_prob=0.1),
    "C_low": dict(extrinsic="condition", m=0.005, regulation="births", birth_prob=0.1),
}
DESIGNS = {
    "1": {"common": COMMON, "arms": ARMS_1, "bin": 20, "plot_age": 400},
    "1b": {
        "common": {**COMMON, "n_genes": 2000, "max_activation_age": 1600, "age_log_max": 2000},
        "arms": {k: ARMS_1[k] for k in ("U_low", "U_high", "D_low", "D_high")},
        "bin": 40,
        "plot_age": 1600,
    },
}


def run_path(out, arm, seed):
    return Path(out) / f"{arm}_s{seed}.npz"


def expected_config(arm, seed, overrides=None, design="1"):
    d = DESIGNS[design]
    return asdict(ms.SimConfig(**{**d["common"], **d["arms"][arm], **(overrides or {}), "arch_seed": seed, "seed": seed}))


def check_config(result, arm, seed, overrides=None, design="1"):
    """Refuse a saved run whose config is not the one this arm and seed
    should have (e.g. a smoke test left in the main run's folder)."""
    expected = expected_config(arm, seed, overrides, design)
    if result["config"] != expected:
        diff = {k: (result["config"].get(k), v) for k, v in expected.items() if result["config"].get(k) != v}
        raise ValueError(f"{arm} seed {seed}: saved config differs from the registered one: {diff}")


def _run_one(job):
    out, arm, seed, overrides, design = job
    path = run_path(out, arm, seed)
    if path.exists():
        check_config(ms.load_result(path), arm, seed, overrides, design)
        return str(path), "skipped"
    cfg = ms.SimConfig(**expected_config(arm, seed, overrides, design))
    result = ms.simulate(cfg)
    tmp = path.with_name(path.stem + ".tmp.npz")
    ms.save_result(result, tmp)
    tmp.replace(path)
    return str(path), "done"


def run(out, workers, seeds=SEEDS, overrides=None, design="1"):
    jobs = [(out, arm, seed, overrides or {}, design) for seed in seeds for arm in DESIGNS[design]["arms"]]
    Path(out).mkdir(parents=True, exist_ok=True)
    with Pool(workers) as pool:
        for path, status in pool.imap_unordered(_run_one, jobs):
            print(status, path, flush=True)


def run_summary(result, bin_width=20):
    BIN = bin_width
    hazard_genes = ~result["is_control"]
    rho, p = ms.spearman(result["activation_age"][hazard_genes], result["newborn_freqs"][hazard_genes])
    centres, ratios, control_mean = ms.frequency_ratio_by_age(result, BIN)
    _, ratios_final, control_final = ms.frequency_ratio_by_age(result, BIN, source="final_freqs")
    total = {c: int(result["deaths"][c].sum()) for c in ms.CAUSES}
    n_deaths = sum(total.values())
    reg = dict(zip(ms.REGULATION_KEYS, (int(v) for v in result["regulation_log"])))
    logged = reg["steps_logged"]
    snaps = result["snap_freqs"]
    control_traj = snaps[:, result["is_control"]].mean(axis=1) if len(snaps) else np.array([])
    quarter = [float(control_traj[int(f * (len(control_traj) - 1))]) for f in (0.5, 0.75, 1.0)] if len(control_traj) else None
    ages = np.arange(len(result["deaths"]["extrinsic"]))
    valid = bool(
        result["extinct_at"] is None
        and int(result["newborn_count"]) > 0
        and control_mean > 0
        and np.isfinite(ratios).all()
    )
    return {
        "extinct_at": result["extinct_at"],
        "endpoint_valid": valid,
        "A50": ms.onset_age(result, BIN) if valid else None,
        "A50_final_census": ms.onset_age(result, BIN, source="final_freqs"),
        "spearman_rho": rho,
        "spearman_p": p,
        "first_bin_ratio": float(ratios[0]),
        "control_mean_freq": control_mean,
        "control_mean_freq_final_census": control_final,
        "control_census_freq_at_50_75_100pct": quarter,
        "newborns_in_window": int(result["newborn_count"]),
        "deaths_by_cause": total,
        "extrinsic_share": total["extrinsic"] / n_deaths if n_deaths else None,
        "mean_age_at_death": float(sum((ages * result["deaths"][c]).sum() for c in ms.CAUSES) / n_deaths)
        if n_deaths
        else None,
        "share_steps_culled": reg["steps_culled"] / logged if logged else None,
        "share_steps_at_K": reg["steps_full"] / logged if logged else None,
        "final_mean_generation": float(result["final_generation"].mean()) if len(result["final_generation"]) else None,
        "bin_centres": centres.tolist(),
        "ratios": ratios.tolist(),
        "ratios_final_census": ratios_final.tolist(),
    }


def _censored(value):
    """A50 with a missing crossing read as right-censored (beyond range)."""
    return np.inf if value is None else value


def directional(summaries, hi, lo, predict):
    """Per seed, whether A50(hi) − A50(lo) has the predicted sign
    ("negative" or "positive"), with missing A50s right-censored; a seed
    where both are censored is undetermined (counts as not met)."""
    per_seed = {}
    for s in SEEDS:
        if not (summaries[hi][s]["endpoint_valid"] and summaries[lo][s]["endpoint_valid"]):
            per_seed[s] = {"diff": None, "ok": False, "note": "invalid endpoint (extinct or no newborns)"}
            continue
        a, b = summaries[hi][s]["A50"], summaries[lo][s]["A50"]
        if a is None and b is None:
            per_seed[s] = {"diff": None, "ok": False, "note": "both censored"}
            continue
        diff = _censored(a) - _censored(b)
        ok = diff < 0 if predict == "negative" else diff > 0
        per_seed[s] = {"diff": None if not np.isfinite(diff) else float(diff), "ok": bool(ok), "note": "censored" if not np.isfinite(diff) else ""}
    return all(v["ok"] for v in per_seed.values()), per_seed


def finite_diffs(summaries, hi, lo):
    diffs = []
    for s in SEEDS:
        a, b = summaries[hi][s]["A50"], summaries[lo][s]["A50"]
        if a is None or b is None:
            return None
        diffs.append(a - b)
    return diffs


def evaluate(summaries):
    """The pre-registered tests from per-run summaries {arm: {seed: summary}}."""
    t1_runs = {}
    for arm in ("U_low", "U_high"):
        for s in SEEDS:
            r = summaries[arm][s]
            t1_runs[f"{arm}_s{s}"] = bool(
                r["endpoint_valid"]
                and r["spearman_rho"] > 0 and r["spearman_p"] < 0.01 and r["A50"] is not None and r["first_bin_ratio"] < 0.25
            )
    t2, t2_seeds = directional(summaries, "U_high", "U_low", "negative")
    has_c = "C_high" in summaries
    t4, t4_seeds = directional(summaries, "C_high", "U_high", "positive") if has_c else (None, "not run in this design")
    u_diffs = finite_diffs(summaries, "U_high", "U_low")
    d_diffs = finite_diffs(summaries, "D_high", "D_low")
    if u_diffs is None or d_diffs is None:
        t3, t3_note = False, "not evaluable: a U or D run has no A50"
    else:
        t3, t3_note = bool(abs(np.mean(d_diffs)) < 0.25 * abs(np.mean(u_diffs))), ""
    expl = finite_diffs(summaries, "C_high", "C_low") if "C_low" in summaries else None
    return {
        "T1_MA_reproduced": {"met": all(t1_runs.values()), "per_run": t1_runs},
        "T2_uniform_m_births": {"met": t2, "per_seed_high_minus_low": t2_seeds},
        "T3_abrams_deaths": {
            "met": t3,
            "note": t3_note,
            "D_high_minus_low": d_diffs,
            "U_high_minus_low": u_diffs,
            "mean_D": None if d_diffs is None else float(np.mean(d_diffs)),
            "sd_D": None if d_diffs is None else float(np.std(d_diffs, ddof=1)),
            "bound": None if u_diffs is None else float(0.25 * abs(np.mean(u_diffs))),
        },
        "T4_condition_vs_uniform": {"met": t4, "per_seed_C_minus_U_at_high_m": t4_seeds},
        "exploratory_C_high_minus_C_low": expl,
    }


def plot(out, results, summaries, plot_age=400, name="step1_summary.png"):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colours = {
        "U_low": "#1f77b4",
        "U_high": "#d62728",
        "D_low": "#9ecae1",
        "D_high": "#fc9272",
        "C_high": "#2ca02c",
        "C_low": "#98df8a",
    }
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    ax = axes[0, 0]
    arms = list(results)
    a = plot_age + 1
    for arm in arms:
        rows = [summaries[arm][s]["ratios"] for s in SEEDS]
        centres = summaries[arm][SEEDS[0]]["bin_centres"]
        mean = np.mean(rows, axis=0)
        ax.plot(centres, mean, color=colours[arm], label=arm)
        ax.fill_between(centres, np.min(rows, axis=0), np.max(rows, axis=0), color=colours[arm], alpha=0.15)
    ax.axhline(1, color="k", lw=0.5)
    ax.axhline(0.5, color="k", lw=0.5, ls=":")
    ax.set(xlabel="activation age", ylabel="hazard-gene freq / control freq", title="mutant frequency vs activation age")
    ax.legend()

    ax = axes[0, 1]
    for arm in arms:
        curves = [ms.survivorship(results[arm][s])[0] for s in SEEDS]
        ax.plot(np.mean(curves, axis=0)[:a], color=colours[arm], label=arm)
    ax.set(xlabel="age", ylabel="l(x)", yscale="log", title="survivorship (after burn-in)", ylim=(1e-4, 1.2))

    ax = axes[1, 0]
    for arm in [x for x in ("U_low", "U_high", "C_high") if x in results]:
        qs = [ms.survivorship(results[arm][s])[2] for s in SEEDS]
        for cause, ls in (("senescence", "-"), ("extrinsic", "--")):
            q = np.nanmean([qq[cause][:a] for qq in qs], axis=0)
            ax.plot(q, color=colours[arm], ls=ls, label=f"{arm} {cause}")
    ax.set(xlabel="age", ylabel="q(x)", yscale="log", title="age-specific hazard by cause", ylim=(1e-4, 1))
    ax.legend(fontsize=7)

    ax = axes[1, 1]
    for arm in arms:
        curves = [results[arm][s]["intrinsic_hazard_curve"] for s in SEEDS]
        ax.plot(results[arm][SEEDS[0]]["curve_ages"], np.mean(curves, axis=0), color=colours[arm], label=arm)
    ax.set(xlabel="age", ylabel="mean intrinsic death prob / step", yscale="log", title="evolved intrinsic hazard")
    fig.tight_layout()
    fig.savefig(Path(out) / name, dpi=130)
    plt.close(fig)


def analyze(out, overrides=None, design="1"):
    d = DESIGNS[design]
    ARMS = d["arms"]
    results = {arm: {s: ms.load_result(run_path(out, arm, s)) for s in SEEDS} for arm in ARMS}
    for arm in ARMS:
        for s in SEEDS:
            check_config(results[arm][s], arm, s, overrides, design)
    summaries = {arm: {s: run_summary(results[arm][s], d["bin"]) for s in SEEDS} for arm in ARMS}
    tests = evaluate(summaries)
    table = {
        arm: {
            "A50": [summaries[arm][s]["A50"] for s in SEEDS],
            "A50_final_census": [summaries[arm][s]["A50_final_census"] for s in SEEDS],
            "share_steps_culled": [summaries[arm][s]["share_steps_culled"] for s in SEEDS],
            "share_steps_at_K": [summaries[arm][s]["share_steps_at_K"] for s in SEEDS],
            "extrinsic_share": [summaries[arm][s]["extrinsic_share"] for s in SEEDS],
            "mean_age_at_death": [summaries[arm][s]["mean_age_at_death"] for s in SEEDS],
            "final_mean_generation": [summaries[arm][s]["final_mean_generation"] for s in SEEDS],
            "control_mean_freq": [summaries[arm][s]["control_mean_freq"] for s in SEEDS],
            "extinct": [summaries[arm][s]["extinct_at"] for s in SEEDS],
        }
        for arm in ARMS
    }
    payload = {"tests": tests, "arms": table, "runs": {arm: {str(s): summaries[arm][s] for s in SEEDS} for arm in ARMS}}
    (Path(out) / "summary.json").write_text(json.dumps(payload, indent=2))
    plot(out, results, summaries, d["plot_age"], f"step{design}_summary.png")
    print(json.dumps({"tests": tests, "arms": table}, indent=2))


def smoke_overrides(steps):
    if steps is None:
        return {}
    return {"steps": steps, "burn_in": steps // 2, "newborn_window": max(1, steps // 10)}


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("out")
    r.add_argument("--workers", type=int, default=4)
    r.add_argument("--steps", type=int, default=None, help="override (smoke tests only)")
    r.add_argument("--design", choices=sorted(DESIGNS), default="1")
    a = sub.add_parser("analyze")
    a.add_argument("out")
    a.add_argument("--steps", type=int, default=None, help="the override the runs used (smoke tests only)")
    a.add_argument("--design", choices=sorted(DESIGNS), default="1")
    args = p.parse_args()
    overrides = smoke_overrides(args.steps)
    if args.cmd == "run":
        run(args.out, args.workers, overrides=overrides, design=args.design)
    else:
        analyze(args.out, overrides, args.design)


if __name__ == "__main__":
    main()
