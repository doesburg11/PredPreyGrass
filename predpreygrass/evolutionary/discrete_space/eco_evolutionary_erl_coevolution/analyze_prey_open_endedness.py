"""§12 analysis: does the prey's innate (genome) policy keep moving into new
regions faster than neutral markers carried on the same pedigree?

Reads `prey_lineage/*.npz` written by `study.py` (PreyLog) with
`prey_markers=3, prey_log_mod=20`. Per logged prey: the innate action network A,
three never-expressed marker networks B1-B3 (same parents, crossover and
mutation as A, own random generator), and the live (learned) action network at
death or at the budget.

Per run, A and each marker are scored on the SAME 300 prey per birth window and
the SAME permutation shuffles (§11's `window_metrics`). The per-run marker value
of every metric is the median over the three markers. Confirmatory test,
interim futility rule and decision rule: RESULTS.md §12.

Subcommands:
    identity  compare finished runs with the step2wide_8e28093 records (alarm)
    interim   seeds 1-50 only, once all of them have ended (futility check)
    final     seeds 1-100, once all have ended (confirmatory verdict + descriptives).
              If the batch was stopped at interim, the interim output is the verdict.
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np

from predpreygrass.evolutionary.discrete_space.eco_evolutionary_erl_coevolution.study import prey_logged
from predpreygrass.evolutionary.discrete_space.eco_evolutionary_erl_coevolution.analyze_open_endedness import (
    descriptors,
    run_records,
    subsample_windows,
    tv_distance,
    window_edges,
    window_metrics,
)

VISUAL = (0.0, 0.5, 1.0)
IN_TREE = (0.0, 1.0)
HEALTHS = (0.5, 1.0)
ENERGIES = (0.25, 0.75)
MIN_USABLE = 10
N_MARKERS = 3
RAW_KEYS = ("late_novelty", "final_novelty", "null_late_novelty", "null_final_novelty")
METRIC_KEYS = RAW_KEYS + ("excess_late", "excess_final", "late_change", "return_ratio", "net_displacement")
IDENTITY_FIELDS = ("end_step", "end_reason", "final_agents", "final_carnivores", "carnivore_births",
                   "carnivore_kills")
INTERIM_SEEDS = tuple(range(1, 51))
FINAL_SEEDS = tuple(range(1, 101))
LOG_MOD = 20


def probe_observations() -> np.ndarray:
    """648 probes in the world's prey input order: visual N, S, E, W, in_tree,
    health, energy (world._observe_agent)."""
    rows = [list(v) + [t, h, e] for v in itertools.product(VISUAL, repeat=4)
            for t in IN_TREE for h in HEALTHS for e in ENERGIES]
    return np.array(rows, dtype=np.float64)


class IntegrityError(RuntimeError):
    """A missing or corrupt prey log: must be fixed or rerun, never excluded."""


def load_prey(path: Path, expected_n: int | None = None, mod: int = LOG_MOD) -> dict[str, np.ndarray]:
    try:
        with np.load(path) as z:
            data = {k: z[k] for k in z.files}
    except Exception as exc:  # unreadable file
        raise IntegrityError(f"{path}: unreadable ({exc})") from exc
    meta = ("agent_id", "born_step", "generation", "death_step", "censored")
    missing = [k for k in meta + ("a_w", "a_b", "m_w", "m_b", "l_w", "l_b") if k not in data]
    if missing:
        raise IntegrityError(f"{path}: missing arrays {missing}")
    n = len(data["agent_id"])
    for k in meta:
        if data[k].shape != (n,) or not np.issubdtype(data[k].dtype, np.integer):
            raise IntegrityError(f"{path}: {k} must be an integer vector of length {n}")
    if ((data["born_step"] < 0) | (data["generation"] < 0) | (data["death_step"] < data["born_step"])).any():
        raise IntegrityError(f"{path}: out-of-range born_step/generation/death_step")
    if not np.isin(data["censored"], (0, 1)).all():
        raise IntegrityError(f"{path}: censored must be 0/1")
    if expected_n is not None and n != expected_n:
        raise IntegrityError(f"{path}: {n} records, results.jsonl says {expected_n}")
    if not all(prey_logged(int(i), mod) for i in data["agent_id"]):
        raise IntegrityError(f"{path}: records for prey outside the logging rule")
    shapes = {"a_w": (n, 7, 4), "a_b": (n, 4), "m_w": (n, N_MARKERS, 7, 4), "m_b": (n, N_MARKERS, 4),
              "l_w": (n, 7, 4), "l_b": (n, 4)}
    for k, shape in shapes.items():
        if data[k].shape != shape:
            raise IntegrityError(f"{path}: {k} has shape {data[k].shape}, expected {shape}")
        if not np.isfinite(data[k]).all():
            raise IntegrityError(f"{path}: non-finite values in {k}")
    if len(np.unique(data["agent_id"])) != n:
        raise IntegrityError(f"{path}: duplicate agent ids")
    return data


def diagnostics(desc: np.ndarray, logits_spread: np.ndarray, n_windows: int) -> dict:
    """Per window: probe-averaged logit spread (max - min, offset-free), policy
    entropy, and within-window diversity (mean TV distance of individuals to the
    window mean)."""
    n_sub = len(desc) // n_windows
    out = {"logit_spread": [], "entropy": [], "diversity": []}
    for w in range(n_windows):
        d = desc[w * n_sub:(w + 1) * n_sub].astype(np.float64)
        mean = d.mean(axis=0)
        out["logit_spread"].append(float(logits_spread[w * n_sub:(w + 1) * n_sub].mean()))
        out["entropy"].append(float(-(d * np.log(np.clip(d, 1e-12, None))).sum(axis=2).mean()))
        out["diversity"].append(float(np.mean([tv_distance(x, mean) for x in d])))
    return out


def _spread(weights: np.ndarray, bias: np.ndarray, probes: np.ndarray) -> np.ndarray:
    logits = np.einsum("po,coa->cpa", probes, weights) + bias[:, None, :]
    return (logits.max(axis=2) - logits.min(axis=2)).mean(axis=1)


def analyze_run(path: Path, probes: np.ndarray, seed: int, args, data: dict | None = None) -> dict | str:
    data = load_prey(path) if data is None else data
    born = data["born_step"]
    eligible = (data["generation"] > 0) & (born >= args.start) & (born < args.end)
    edges = window_edges(args.start, args.end, args.window)
    picks = subsample_windows(np.where(eligible, born, -1), edges, args.window, args.n_sub,
                              np.random.default_rng([args.seed, seed]))
    if picks is None:
        return "excluded_low_births"
    idx = np.concatenate(picks)
    nets = {"A": (data["a_w"][idx], data["a_b"][idx]), "learned": (data["l_w"][idx], data["l_b"][idx])}
    for k in range(N_MARKERS):
        nets[f"B{k + 1}"] = (data["m_w"][idx, k], data["m_b"][idx, k])
    out = {"networks": {}, "learned_age_at_death_median": float(np.median(data["death_step"][idx] - born[idx])),
           "learned_censored_fraction": float(data["censored"][idx].mean())}
    for name, (w, b) in nets.items():
        w, b = w.astype(np.float64), b.astype(np.float64)
        desc = descriptors(w, b, probes).astype(np.float32)
        # Same permutation shuffles for every network: a fresh generator with the same seed.
        m = window_metrics(desc, len(edges), edges, args.late, args.final, args.n_perm,
                           np.random.default_rng([args.seed, seed, 1]))
        m["diagnostics"] = diagnostics(desc, _spread(w, b, probes), len(edges))
        out["networks"][name] = m
    markers = [out["networks"][f"B{k + 1}"] for k in range(N_MARKERS)]
    out["marker_median"] = {key: float(np.median([m[key] for m in markers])) for key in METRIC_KEYS}
    out["marker_spread_excess_late"] = float(np.ptp([m["excess_late"] for m in markers]))
    return out


def analyze_batch(batch_dir: Path, tag: str, args, seeds: tuple[int, ...]) -> dict:
    """Exactly the registered `seeds` (all must have ended). Every run's log is
    validated first -- a missing or corrupt log raises IntegrityError, it is
    never an exclusion -- then each run gets metrics or an exclusion reason."""
    probes = probe_observations()
    records = run_records(batch_dir / "results.jsonl", tag, args.strategy)
    missing = sorted(set(seeds) - set(records))
    if missing:
        raise RuntimeError(f"seeds not ended yet: {missing}")
    extra = sorted(set(records) - set(seeds))
    records = {s: records[s] for s in seeds}
    runs = {}
    for seed, rec in sorted(records.items()):
        path = batch_dir / "prey_lineage" / f"{tag}_{args.strategy}_seed{seed}.npz"
        if not path.exists():
            raise IntegrityError(f"missing {path}")
        count = rec.get("n_prey_logged")
        if not isinstance(count, int) or count < 0:
            raise IntegrityError(f"seed {seed}: results record has no valid n_prey_logged ({count!r})")
        data = load_prey(path, expected_n=count)
        if rec["end_reason"] != "budget" or rec["end_step"] < args.end:
            runs[seed] = f"excluded_incomplete_{rec['end_reason']}"
        else:
            runs[seed] = analyze_run(path, probes, seed, args, data)
    return {"n_probes": int(len(probes)), "runs": runs, "seeds_not_used": extra}
    return {"n_probes": int(len(probes)), "runs": runs}


def _valid(run: dict) -> bool:
    nets = [run["networks"]["A"]] + [run["networks"][f"B{k + 1}"] for k in range(N_MARKERS)]
    return all(np.isfinite(n[k]) and n[k] > 0 for n in nets for k in RAW_KEYS)


def usable_pairs(result: dict) -> tuple[list[dict], dict]:
    pairs, exclusions = [], {}
    for run in result["runs"].values():
        reason = run if isinstance(run, str) else (None if _valid(run) else "excluded_nonfinite_or_zero")
        if reason is None:
            pairs.append(run)
        else:
            exclusions[reason] = exclusions.get(reason, 0) + 1
    return pairs, exclusions


def wilcoxon_greater(log_ratios: list[float]) -> float:
    from scipy.stats import wilcoxon
    x = np.asarray(log_ratios, dtype=float)
    if np.all(x == 0):
        return 1.0
    return float(wilcoxon(x, alternative="greater", zero_method="wilcox").pvalue)


def _log_ratios(pairs: list[dict], key: str) -> list[float]:
    return [float(np.log(r["networks"]["A"][key]) - np.log(r["marker_median"][key])) for r in pairs]


def confirmatory(pairs: list[dict]) -> dict:
    tests = {
        "p_excess_late": wilcoxon_greater(_log_ratios(pairs, "excess_late")),
        "p_excess_final": wilcoxon_greater(_log_ratios(pairs, "excess_final")),
        "p_raw_late": wilcoxon_greater(_log_ratios(pairs, "late_novelty")),
        "p_raw_final": wilcoxon_greater(_log_ratios(pairs, "final_novelty")),
    }
    ratio = float(np.median([r["networks"]["A"]["excess_late"] / r["marker_median"]["excess_late"] for r in pairs]))
    return {**tests, "median_ratio_excess_late": ratio}


def summarize(result: dict) -> dict:
    pairs, exclusions = usable_pairs(result)
    s = {"n_usable": len(pairs), "exclusions": exclusions}
    if len(pairs) < MIN_USABLE:
        s["verdict"] = "INSUFFICIENT_DATA"
        return s
    c = confirmatory(pairs)
    s.update(c)
    open_ = (all(c[k] < 0.05 for k in ("p_excess_late", "p_excess_final", "p_raw_late", "p_raw_final"))
             and c["median_ratio_excess_late"] >= 1.25)
    s["verdict"] = "OPEN" if open_ else "NOT_SHOWN"
    s["descriptive"] = descriptives(pairs)
    return s


def interim(result: dict) -> dict:
    pairs, exclusions = usable_pairs(result)
    s = {"n_usable": len(pairs), "exclusions": exclusions}
    if len(pairs) < MIN_USABLE:
        s["decision"] = "INSUFFICIENT_DATA_PAUSE"
        return s
    c = confirmatory(pairs)
    s.update(c)
    stop = c["median_ratio_excess_late"] < 1.0 and c["p_excess_late"] > 0.5
    s["decision"] = "STOP_NOT_SHOWN" if stop else "CONTINUE"
    return s


def descriptives(pairs: list[dict]) -> dict:
    def med(net, key):
        vals = [r["networks"][net][key] if net != "marker" else r["marker_median"][key] for r in pairs]
        return float(np.nanmedian(vals))

    d = {}
    for net in ("A", "B1", "B2", "B3", "marker", "learned"):
        d[net] = {key: med(net, key) for key in METRIC_KEYS}
    d["p_reverse_marker_greater_excess_late"] = wilcoxon_greater([-x for x in _log_ratios(pairs, "excess_late")])
    d["p_reverse_marker_greater_raw_late"] = wilcoxon_greater([-x for x in _log_ratios(pairs, "late_novelty")])
    d["median_marker_spread_excess_late"] = float(np.median([r["marker_spread_excess_late"] for r in pairs]))
    d["frac_A_excess_late_above_1.25"] = float(np.mean([r["networks"]["A"]["excess_late"] > 1.25 for r in pairs]))
    for net in ("A", "B1", "learned"):
        for key in ("logit_spread", "entropy", "diversity"):
            series = np.array([r["networks"][net]["diagnostics"][key] for r in pairs])
            d[f"{net}_{key}_first_last_window"] = [float(np.median(series[:, 0])), float(np.median(series[:, -1]))]
    d["learned_age_at_death_median"] = float(np.median([r["learned_age_at_death_median"] for r in pairs]))
    d["learned_censored_fraction_median"] = float(np.median([r["learned_censored_fraction"] for r in pairs]))
    return d


def versions() -> dict:
    import platform

    import scipy
    return {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__}


def identity_check(batch_dir: Path, tag: str, ref_jsonl: Path, ref_tag: str, strategy: str) -> list:
    new, ref = run_records(batch_dir / "results.jsonl", tag, strategy), run_records(ref_jsonl, ref_tag, strategy)
    mismatches = []
    for seed, rec in sorted(new.items()):
        if seed not in ref:
            mismatches.append((seed, "no reference record"))
            continue
        diff = {f: (ref[seed][f], rec[f]) for f in IDENTITY_FIELDS if ref[seed][f] != rec[f]}
        if diff:
            mismatches.append((seed, diff))
    return mismatches


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=("identity", "interim", "final"))
    p.add_argument("--batch-dir", type=Path, required=True)
    p.add_argument("--tag", required=True)
    p.add_argument("--strategy", default="ERL")
    p.add_argument("--ref-jsonl", type=Path, default=Path.home() / "simulation_results/erl_results/coevo_step2c/results.jsonl")
    p.add_argument("--ref-tag", default="step2wide_8e28093")
    p.add_argument("--start", type=int, default=20_000)
    p.add_argument("--end", type=int, default=60_000)
    p.add_argument("--window", type=int, default=2_000)
    p.add_argument("--late", type=int, default=40_000)
    p.add_argument("--final", type=int, default=50_000)
    p.add_argument("--n-sub", type=int, default=300)
    p.add_argument("--n-perm", type=int, default=20)
    p.add_argument("--seed", type=int, default=12345)
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    batch_dir = args.batch_dir.expanduser()

    if args.cmd == "identity":
        mismatches = identity_check(batch_dir, args.tag, args.ref_jsonl, args.ref_tag, args.strategy)
        n = len(run_records(batch_dir / "results.jsonl", args.tag, args.strategy))
        print(json.dumps({"checked": n, "mismatches": mismatches}))
        sys.exit(1 if mismatches else 0)

    seeds = INTERIM_SEEDS if args.cmd == "interim" else FINAL_SEEDS
    result = analyze_batch(batch_dir, args.tag, args, seeds)
    result["summary"] = interim(result) if args.cmd == "interim" else summarize(result)
    result["args"] = {k: str(v) for k, v in vars(args).items()}
    result["versions"] = versions()
    out = args.out or batch_dir / f"prey_open_endedness_{args.cmd}.json"
    out.write_text(json.dumps(result, indent=1))
    print(json.dumps(result["summary"], indent=1))


if __name__ == "__main__":
    main()
