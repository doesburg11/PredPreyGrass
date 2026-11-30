"""§13 analysis: MODES-style reanalysis of the §12 prey data.

Do discrete innate-policy types of the prey cross an occupancy threshold for the
first observed time more often for genome A than for neutral markers B1-B3 on
the same pedigree? Registered design: RESULTS.md §13. MODES reference:
devosoft/Empirical include/emp/Evolve/OEE.hpp (change, novelty, diversity).

Steps:
1. Cohort: exactly the runs the §12 interim analysed (its JSON), all logs
   validated with `load_prey`; any missing/corrupt log is an IntegrityError.
2. Same individuals as §12: eligible = generation > 0 and birth in 20k-60k,
   `subsample_windows` with default_rng([12345, seed]).
3. Type = argmax action string over a probe set (float64 logits, ties to the
   lowest action). Masked type: probes with top1 - top2 < 0.1 become '?'.
4. Resolution ladder L0 (648) > L1 (32) > L2 (16): pooled singleton fraction
   over run x window x network groups (A, B1-B3, unmasked, never pooled across
   groups); finest level <= 0.5, one global level. Recorded before any
   per-network statistic.
5. Per network: occupancy filter (>= 2 carriers of 300), change, novelty
   against its own archive, novelty fraction, entropy; late = windows 40k-58k.
6. Exact one-sided sign tests, A > marker median, ties = non-successes.

The output file is never overwritten (hard stop: one registered analysis).

Usage:
    python -m predpreygrass.evolutionary.discrete_space.eco_evolutionary_erl_coevolution.analyze_prey_modes \\
        --batch-dir ~/simulation_results/erl_results/coevo_step2c_prey --tag prey_07d404a
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
from pathlib import Path

import numpy as np

from predpreygrass.evolutionary.discrete_space.eco_evolutionary_erl_coevolution import analyze_prey_open_endedness as po
from predpreygrass.evolutionary.discrete_space.eco_evolutionary_erl_coevolution.analyze_open_endedness import (
    run_records,
    subsample_windows,
    window_edges,
)

START, END, WINDOW, LATE, FINAL = 20_000, 60_000, 2_000, 40_000, 50_000
N_SUB = 300
SUBSAMPLE_SEED = 12345
MIN_CARRIERS = 2
MASK_MARGIN = 0.1
MASK_SYMBOL = 255
SINGLETON_BAR = 0.5
SIZE_GATE = 1.25
LEVELS = ("L0", "L1", "L2")
MARKERS = ("B1", "B2", "B3")
LADDER_NETS = ("A",) + MARKERS
OUT_FILE = "prey_modes_result.json"
LOCK_FILE = "prey_modes.lock"
INTERIM_FILE = "prey_open_endedness_interim.json"
REGISTERED_TAG = "prey_07d404a"
REGISTERED_SEEDS = tuple(s for s in range(1, 51) if s != 28)


# ---------------------------------------------------------------- probes / types

def level_probe_index(probes: np.ndarray) -> dict[str, np.ndarray]:
    """Row indices of the 648 §12 probes for each ladder level."""
    visual01 = np.isin(probes[:, :4], (0.0, 1.0)).all(axis=1)
    base = visual01 & (probes[:, 5] == 1.0) & (probes[:, 6] == 0.75)
    return {"L0": np.arange(len(probes)),
            "L1": np.flatnonzero(base),
            "L2": np.flatnonzero(base & (probes[:, 4] == 0.0))}


def logits(w: np.ndarray, b: np.ndarray, probes: np.ndarray) -> np.ndarray:
    """(n, P, A) pre-softmax logits, float64."""
    return np.einsum("po,noa->npa", probes.astype(np.float64), w.astype(np.float64)) + b.astype(np.float64)[:, None, :]


def margins(lg: np.ndarray) -> np.ndarray:
    top2 = np.sort(lg, axis=2)[:, :, -2:]
    return top2[:, :, 1] - top2[:, :, 0]


def type_codes(lg: np.ndarray, masked: bool = False) -> np.ndarray:
    """(n, P) uint8 symbol strings: argmax action (first max on ties), or
    MASK_SYMBOL where the top1 - top2 margin is strictly below MASK_MARGIN."""
    codes = np.argmax(lg, axis=2).astype(np.uint8)
    if masked:
        codes[margins(lg) < MASK_MARGIN] = MASK_SYMBOL
    return codes


def as_types(codes: np.ndarray) -> list[bytes]:
    return [row.tobytes() for row in codes]


def singleton_count(types: list[bytes]) -> int:
    """Individuals whose type occurs exactly once in this group."""
    _, counts = np.unique(np.array(types, dtype=object), return_counts=True)
    return int((counts == 1).sum())


def choose_level(singletons: dict[str, int], totals: dict[str, int]) -> tuple[str | None, dict[str, float]]:
    fractions = {lv: singletons[lv] / totals[lv] for lv in LEVELS}
    for lv in LEVELS:
        if fractions[lv] <= SINGLETON_BAR:
            return lv, fractions
    return None, fractions


# ---------------------------------------------------------------- MODES metrics

def modes_series(window_types: list[list[bytes]]) -> dict[str, list[float]]:
    """OEE.hpp-style change/novelty/diversity per window. Window 0 seeds the
    archive (S_0 = F_0) and has no change/novelty value; for t >= 1 novelty
    is against S_{t-1}, then S_t = S_{t-1} | F_t."""
    out = {k: [] for k in ("change", "novelty", "novelty_fraction", "ecology", "n_passing", "carrier_fraction")}
    archive: set[bytes] = set()
    prev: set[bytes] = set()
    for t, types in enumerate(window_types):
        uniq, counts = np.unique(np.array(types, dtype=object), return_counts=True)
        keep = counts >= MIN_CARRIERS
        passing = set(uniq[keep].tolist())
        carriers = counts[keep]
        if carriers.sum() > 0:
            p = carriers / carriers.sum()
            entropy = float(-(p * np.log(p)).sum())
        else:
            entropy = 0.0
        if t == 0:
            archive |= passing
            prev = passing
            continue
        novel = len(passing - archive)
        out["change"].append(float(len(passing - prev)))
        out["novelty"].append(float(novel))
        out["novelty_fraction"].append(novel / len(passing) if passing else 0.0)
        out["ecology"].append(entropy)
        out["n_passing"].append(float(len(passing)))
        out["carrier_fraction"].append(float(carriers.sum() / len(types)))
        archive |= passing
        prev = passing
    return out


def period_means(series: dict[str, list[float]], starts: list[int]) -> dict[str, float]:
    """Late = windows starting at LATE..; final = FINAL... `starts` are the
    window starts of t >= 1 (aligned with the series)."""
    s = np.array(starts)
    late, final = s >= LATE, s >= FINAL
    out = {}
    for k, v in series.items():
        v = np.array(v)
        out[f"late_{k}"] = float(v[late].mean())
        out[f"final_{k}"] = float(v[final].mean())
    return out


# ---------------------------------------------------------------- per run

def run_networks(data: dict, seed: int) -> tuple[dict[str, tuple[np.ndarray, np.ndarray]], list[np.ndarray]]:
    born = data["born_step"]
    eligible = (data["generation"] > 0) & (born >= START) & (born < END)
    edges = window_edges(START, END, WINDOW)
    picks = subsample_windows(np.where(eligible, born, -1), edges, WINDOW, N_SUB,
                              np.random.default_rng([SUBSAMPLE_SEED, seed]))
    if picks is None:
        raise po.IntegrityError(f"seed {seed}: fewer than {N_SUB} eligible births in a window (was usable in §12)")
    idx = np.concatenate(picks)
    nets = {"A": (data["a_w"][idx], data["a_b"][idx]), "learned": (data["l_w"][idx], data["l_b"][idx])}
    for k, name in enumerate(MARKERS):
        nets[name] = (data["m_w"][idx, k], data["m_b"][idx, k])
    return nets, picks


def split_windows(types: list[bytes], n_windows: int) -> list[list[bytes]]:
    return [types[w * N_SUB:(w + 1) * N_SUB] for w in range(n_windows)]


def run_singletons(nets: dict, probes: np.ndarray, level_idx: dict[str, np.ndarray], n_windows: int):
    """Singleton and total counts per level for the ladder groups (A, B1-B3, unmasked)."""
    single = {lv: 0 for lv in LEVELS}
    total = {lv: 0 for lv in LEVELS}
    for name in LADDER_NETS:
        w, b = nets[name]
        lg = logits(w, b, probes)
        for lv in LEVELS:
            types = as_types(type_codes(lg[:, level_idx[lv], :]))
            for group in split_windows(types, n_windows):
                single[lv] += singleton_count(group)
                total[lv] += len(group)
    return single, total


def run_metrics(nets: dict, probes: np.ndarray, idx: np.ndarray, n_windows: int) -> dict:
    starts = window_edges(START, END, WINDOW)[1:]
    out = {}
    for name, (w, b) in nets.items():
        lg = logits(w, b, probes[idx])
        res = {}
        variants = (False, True) if name != "learned" else (False,)
        for masked in variants:
            series = modes_series(split_windows(as_types(type_codes(lg, masked)), n_windows))
            res["masked" if masked else "unmasked"] = period_means(series, starts)
        m = margins(lg)
        res["median_margin"] = float(np.median(m))
        res["masked_probe_fraction"] = float((m < MASK_MARGIN).mean())
        out[name] = res
    return out


# ---------------------------------------------------------------- statistics

def sign_test_greater(a: list[float], b: list[float]) -> dict:
    from scipy.stats import binomtest
    k = int(sum(x > y for x, y in zip(a, b)))
    n = len(a)
    return {"k": k, "n": n, "p": float(binomtest(k, n, 0.5, alternative="greater").pvalue)}


def marker_median(run: dict, variant: str, key: str) -> float:
    return float(np.median([run[m][variant][key] for m in MARKERS]))


def paired(runs: list[dict], variant: str, key: str) -> tuple[list[float], list[float]]:
    return [r["A"][variant][key] for r in runs], [marker_median(r, variant, key) for r in runs]


def decide(level: str | None, runs: list[dict]) -> dict:
    """Order: DEGENERATE > INSUFFICIENT_DATA > OPEN > NOT_SHOWN (integrity
    failures raise before this point)."""
    if level is None:
        return {"verdict": "DEGENERATE"}
    if len(runs) < po.MIN_USABLE:
        return {"verdict": "INSUFFICIENT_DATA", "n_runs": len(runs)}
    a, m = paired(runs, "unmasked", "late_novelty")
    c1 = sign_test_greater(a, m)
    c2 = sign_test_greater(*paired(runs, "unmasked", "late_novelty_fraction"))
    ratios = [(x + 1.0) / (y + 1.0) for x, y in zip(a, m)]
    c3 = float(np.median(ratios))
    c4 = sign_test_greater(*paired(runs, "masked", "late_novelty"))
    open_ = c1["p"] < 0.05 and c2["p"] < 0.05 and c3 >= SIZE_GATE and c4["p"] < 0.05
    return {"verdict": "OPEN" if open_ else "NOT_SHOWN", "n_runs": len(runs),
            "c1_late_novelty": c1, "c2_late_novelty_fraction": c2,
            "c3_median_ratio_plus1": c3, "c4_masked_late_novelty": c4}


def descriptives(runs: list[dict], seeds: list[int]) -> dict:
    keys = [f"{p}_{k}" for p in ("late", "final")
            for k in ("change", "novelty", "novelty_fraction", "ecology", "n_passing", "carrier_fraction")]
    d = {}
    for variant in ("unmasked", "masked"):
        d[variant] = {
            "A": {k: float(np.median([r["A"][variant][k] for r in runs])) for k in keys},
            "marker": {k: float(np.median([marker_median(r, variant, k) for r in runs])) for k in keys},
        }
    d["unmasked"]["learned"] = {k: float(np.median([r["learned"]["unmasked"][k] for r in runs])) for k in keys}
    a, m = paired(runs, "unmasked", "late_novelty")
    d["late_novelty_A_unadjusted"] = a
    d["late_novelty_marker_unadjusted"] = m
    d["diff_A_minus_marker_late_novelty_by_seed"] = {str(s): x - y for s, x, y in zip(seeds, a, m)}
    d["median_diff_A_minus_marker_late_novelty"] = float(np.median(np.array(a) - np.array(m)))
    d["reverse_p"] = {
        "c1": sign_test_greater(m, a)["p"],
        "c2": sign_test_greater(*reversed(paired(runs, "unmasked", "late_novelty_fraction")))["p"],
        "c4": sign_test_greater(*reversed(paired(runs, "masked", "late_novelty")))["p"],
    }
    for name in ("A",) + MARKERS + ("learned",):
        d[f"{name}_median_margin"] = float(np.median([r[name]["median_margin"] for r in runs]))
        d[f"{name}_masked_probe_fraction"] = float(np.median([r[name]["masked_probe_fraction"] for r in runs]))
    return d


# ---------------------------------------------------------------- batch

def cohort(batch_dir: Path, tag: str, expected_tag: str = REGISTERED_TAG,
           expected_seeds: tuple[int, ...] = REGISTERED_SEEDS) -> list[int]:
    """The runs the §12 interim analysed (dict entries), in seed order. They
    must be exactly the registered tag and seeds."""
    if tag != expected_tag:
        raise po.IntegrityError(f"tag {tag!r} is not the registered {expected_tag!r}")
    saved = json.loads((batch_dir / INTERIM_FILE).read_text())
    if saved.get("tag") != tag:
        raise po.IntegrityError(f"interim file tag {saved.get('tag')!r} != {tag!r}")
    seeds = sorted(int(s) for s, r in saved["runs"].items() if isinstance(r, dict))
    if seeds != sorted(expected_seeds):
        raise po.IntegrityError(f"interim cohort {seeds} != registered {sorted(expected_seeds)}")
    return seeds


def load_cohort(batch_dir: Path, tag: str, strategy: str = "ERL", **expected) -> dict[int, dict]:
    seeds = cohort(batch_dir, tag, **expected)
    records = run_records(batch_dir / "results.jsonl", tag, strategy)
    out = {}
    for seed in seeds:
        rec = records.get(seed)
        if rec is None:
            raise po.IntegrityError(f"seed {seed}: no results record")
        count = rec.get("n_prey_logged")
        if not isinstance(count, int) or count < 0:
            raise po.IntegrityError(f"seed {seed}: no valid n_prey_logged ({count!r})")
        path = batch_dir / "prey_lineage" / f"{tag}_{strategy}_seed{seed}.npz"
        if not path.exists():
            raise po.IntegrityError(f"missing {path}")
        if rec["end_reason"] != "budget" or rec["end_step"] < END:
            raise po.IntegrityError(f"seed {seed}: in the §12 cohort but incomplete")
        out[seed] = po.load_prey(path, expected_n=count)
    return out


def analyze(datasets: dict[int, dict]) -> dict:
    probes = po.probe_observations()
    level_idx = level_probe_index(probes)
    n_windows = len(window_edges(START, END, WINDOW))
    # Pass 1: ladder only (no per-network statistic yet).
    single = {lv: 0 for lv in LEVELS}
    total = {lv: 0 for lv in LEVELS}
    for seed, data in datasets.items():
        nets, _ = run_networks(data, seed)
        s, t = run_singletons(nets, probes, level_idx, n_windows)
        for lv in LEVELS:
            single[lv] += s[lv]
            total[lv] += t[lv]
    level, fractions = choose_level(single, total)
    result = {"ladder": {"pooled_singleton_fraction": fractions, "chosen_level": level,
                         "n_probes": {lv: int(len(level_idx[lv])) for lv in LEVELS}}}
    if level is None:
        result["summary"] = decide(None, [])
        return result
    # Pass 2: per-network MODES metrics at the chosen level.
    runs = {}
    for seed, data in datasets.items():
        nets, _ = run_networks(data, seed)
        runs[seed] = run_metrics(nets, probes, level_idx[level], n_windows)
    ordered = [runs[s] for s in sorted(runs)]
    result["summary"] = decide(level, ordered)
    if result["summary"]["verdict"] in ("OPEN", "NOT_SHOWN"):
        result["descriptive"] = descriptives(ordered, sorted(runs))
    result["runs"] = {str(s): r for s, r in sorted(runs.items())}
    return result


def provenance() -> dict:
    repo = Path(__file__).resolve().parents[4]
    git = lambda *c: subprocess.run(["git", *c], cwd=repo, capture_output=True, text=True).stdout.strip()
    return {"git_head": git("rev-parse", "HEAD"),
            "module_dirty": bool(git("status", "--porcelain", "--", str(Path(__file__).resolve().parent))),
            "versions": po.versions()}


def run_cli(batch_dir: Path, tag: str, **expected) -> dict:
    """Single registered analysis. An exclusive lock file guards against a
    concurrent run; the result is created exclusively and never overwritten.
    The lock is removed afterwards (a failed run leaves no result and no verdict)."""
    out = batch_dir / OUT_FILE
    if out.exists():
        raise SystemExit(f"{out} exists: §13 is a single registered analysis (hard stop), not rerun")
    prov = provenance()
    if prov["module_dirty"]:
        raise SystemExit("module source has uncommitted changes: commit first so the recorded revision ran")
    lock = batch_dir / LOCK_FILE
    try:
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        raise SystemExit(f"{lock} exists: another §13 analysis is running (or crashed: inspect, then remove)")
    os.close(fd)
    try:
        datasets = load_cohort(batch_dir, tag, **expected)
        result = analyze(datasets)
        result.update({"tag": tag, "seeds": sorted(datasets), **prov})
        text = json.dumps(result, indent=1)  # serialise fully before creating the file
        with open(out, "x") as fh:
            fh.write(text)
    finally:
        lock.unlink()
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--batch-dir", type=Path, required=True)
    p.add_argument("--tag", required=True)
    args = p.parse_args()
    result = run_cli(args.batch_dir.expanduser(), args.tag)
    print(json.dumps({"ladder": result["ladder"], "summary": result["summary"]}, indent=1))


if __name__ == "__main__":
    main()
