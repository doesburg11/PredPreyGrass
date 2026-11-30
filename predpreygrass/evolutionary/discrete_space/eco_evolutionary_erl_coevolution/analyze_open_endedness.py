"""Open-endedness check (measure 2): does the birth-cohort mean carnivore policy
keep moving into new regions after the warm-up, faster than drift?

No training, no simulation: reads the existing step-2 `carnivore_lineage/*.csv`
files (one row per carnivore, full genome) and the matching neutral control,
where the genome is inherited and logged but never expressed (pure drift).

Behaviour descriptor. Every carnivore's genome network (same softmax as the
world's `action_probs`) is applied to a fixed, deterministic set of probe
observations for the "rich_memory" input layout (22 inputs). A carnivore's
descriptor is its action distribution on every probe. A window's descriptor is
the mean over an equal-size random subsample of the carnivores born in that
window (birth-cohort mean policy). Distance between two windows = mean over
probes of the total variation distance between the two action distributions.

Per run, over birth windows of `window` steps in [start, end); immigrants
(generation 0) are excluded:
  change_t   = D(w_t, w_{t-1})
  novelty_t  = min over s < t of D(w_t, w_s)     (distance to nearest earlier window)
  null       = the same novelty after randomly permuting window labels among the
               subsampled carnivores (same counts and diversity, no temporal
               order), averaged over `n_perm` permutations
  excess     = observed mean novelty / null mean novelty, for the late windows
               (start >= `late`) and the final windows (start >= `final`)
  return ratio = late novelty / late change   (~1: new ground; << 1: revisiting)

See RESULTS.md section 11 for the pre-registered test and decision rule.
"""

from __future__ import annotations

import argparse
import fcntl
import itertools
import json
from pathlib import Path

import numpy as np

from predpreygrass.evolutionary.discrete_space.eco_evolutionary_erl_coevolution.world import (
    CARN_OBS_LAYOUTS,
    N_ACTIONS,
)

LAYOUT = CARN_OBS_LAYOUTS["rich_memory"]
OBS_DIM = LAYOUT["dim"]
PREY_KINDS = ("living", "sheltered", "corpse")
SIGNALS = (1.0, 0.5)  # nearest / farthest prey within sense range
ENERGIES = (0.25, 0.75)
HEALTHS = (0.5, 1.0)
MIN_USABLE_RUNS = 10


def probe_observations() -> np.ndarray:
    """Deterministic probe set (a restricted subset of possible inputs: at most one
    prey object, at distance 1 or at the sense range; at most one blocked side
    besides any blocked bit fixed by the prey; one previous move or none).

    Consistency with `_observe_carnivore` (prey is checked before terrain):
      - living prey at distance 1 stands on open terrain: blocked bit 0;
      - sheltered prey at distance 1 is in a tree: blocked bit 1;
      - a carcass at distance 1 can lie on open terrain or in a tree: both;
      - prey seen at the sense range means the adjacent cell is open: bit 0.
    """
    prey_cfgs = [None]
    for k in PREY_KINDS:
        for d in range(N_ACTIONS):
            for s in SIGNALS:
                if s == 1.0 and k == "corpse":
                    prey_cfgs += [(k, d, s, 0), (k, d, s, 1)]
                elif s == 1.0 and k == "sheltered":
                    prey_cfgs.append((k, d, s, 1))
                else:
                    prey_cfgs.append((k, d, s, 0))
    blocks = [None] + list(range(N_ACTIONS))
    prevs = [None] + list(range(N_ACTIONS))
    probes = []
    for prey, block, prev, energy, health in itertools.product(prey_cfgs, blocks, prevs, ENERGIES, HEALTHS):
        obs = np.zeros(OBS_DIM)
        if prey is not None:
            kind, d, s, forced_block = prey
            if block == d:
                continue  # the prey direction's blocked bit is fixed by the prey config
            obs[LAYOUT["prey"][kind] + d] = s
            obs[LAYOUT["block"] + d] = forced_block
        if block is not None:
            obs[LAYOUT["block"] + block] = 1.0
        if prev is not None:
            obs[LAYOUT["prev"] + prev] = 1.0
        obs[-2] = energy
        obs[-1] = health
        probes.append(obs)
    return np.unique(np.array(probes), axis=0)


def load_lineage(path: Path) -> dict[str, np.ndarray]:
    data = np.atleast_1d(np.genfromtxt(path, delimiter=",", names=True, dtype=float))
    names = data.dtype.names
    w_cols = [f"w{i}_{j}" for i in range(OBS_DIM) for j in range(N_ACTIONS)]
    b_cols = [f"b{j}" for j in range(N_ACTIONS)]
    missing = [c for c in ["born_step", "generation"] + w_cols + b_cols if c not in names]
    if missing:
        raise ValueError(f"{path}: not a rich_memory lineage file, missing {missing[:3]}")
    weights = np.stack([data[c] for c in w_cols], axis=1).reshape(-1, OBS_DIM, N_ACTIONS)
    bias = np.stack([data[c] for c in b_cols], axis=1)
    if not (np.isfinite(weights).all() and np.isfinite(bias).all() and np.isfinite(data["born_step"]).all()):
        raise ValueError(f"{path}: non-finite genome or born_step values")
    return {"born_step": data["born_step"], "generation": data["generation"], "weights": weights, "bias": bias}


def descriptors(weights: np.ndarray, bias: np.ndarray, probes: np.ndarray) -> np.ndarray:
    """(n_carnivores, n_probes, N_ACTIONS) action probabilities; vectorised
    `networks.action_probs` (checked in the tests)."""
    logits = np.einsum("po,coa->cpa", probes, weights) + bias[:, None, :]
    logits -= logits.max(axis=2, keepdims=True)
    e = np.exp(logits)
    return e / e.sum(axis=2, keepdims=True)


def tv_distance(a: np.ndarray, b: np.ndarray) -> float:
    """Mean over probes of total variation distance between action distributions."""
    return float(0.5 * np.abs(a - b).sum(axis=-1).mean())


def window_edges(start: int, end: int, window: int) -> list[int]:
    if window <= 0 or end <= start or (end - start) % window != 0:
        raise ValueError("need window > 0 and (end - start) a positive multiple of window")
    return list(range(start, end, window))


def subsample_windows(born: np.ndarray, edges: list[int], window: int, n_sub: int,
                      rng: np.random.Generator) -> list[np.ndarray] | None:
    """Indices of exactly `n_sub` carnivores per window, or None if a window has fewer."""
    picks = []
    for lo in edges:
        idx = np.flatnonzero((born >= lo) & (born < lo + window))
        if len(idx) < n_sub:
            return None
        picks.append(np.sort(rng.choice(idx, size=n_sub, replace=False)))
    return picks


def _novelty_change(means: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    n = len(means)
    dist = np.zeros((n, n))
    for i in range(n):
        for j in range(i):
            dist[i, j] = dist[j, i] = tv_distance(means[i], means[j])
    novelty = np.array([dist[t, :t].min() for t in range(1, n)])
    change = np.array([dist[t, t - 1] for t in range(1, n)])
    return novelty, change, dist


def window_metrics(desc: np.ndarray, n_windows: int, edges: list[int], late: int, final: int,
                   n_perm: int, rng: np.random.Generator) -> dict:
    """`desc` holds the subsampled carnivores ordered window by window, an equal
    number per window."""
    n_sub = len(desc) // n_windows
    assert n_sub * n_windows == len(desc)
    labels = np.repeat(np.arange(n_windows), n_sub)

    def means_for(lab):
        return np.stack([desc[lab == w].mean(axis=0) for w in range(n_windows)])

    novelty, change, dist = _novelty_change(means_for(labels))
    starts = np.array(edges[1:])  # novelty/change index t-1 belongs to window t
    late_m, final_m = starts >= late, starts >= final
    if not late_m.any() or not final_m.any():
        raise ValueError("late/final thresholds leave no windows")
    null_late, null_final = [], []
    for _ in range(n_perm):
        nov_p, _, _ = _novelty_change(means_for(rng.permutation(labels)))
        null_late.append(nov_p[late_m].mean())
        null_final.append(nov_p[final_m].mean())
    late_nov, final_nov = float(novelty[late_m].mean()), float(novelty[final_m].mean())
    late_change = float(change[late_m].mean())
    nl, nf = float(np.mean(null_late)), float(np.mean(null_final))
    return {
        "late_novelty": late_nov,
        "final_novelty": final_nov,
        "null_late_novelty": nl,
        "null_final_novelty": nf,
        "excess_late": late_nov / nl if nl > 0 else float("nan"),
        "excess_final": final_nov / nf if nf > 0 else float("nan"),
        "late_change": late_change,
        "return_ratio": late_nov / late_change if late_change > 0 else float("nan"),
        "net_displacement": float(dist[-1, 0]),
        "novelty": novelty.tolist(),
        "change": change.tolist(),
        "window_starts": edges,
    }


def run_records(results_jsonl: Path, tag: str, strategy: str) -> dict[int, dict]:
    recs: dict[int, dict] = {}
    # Shared lock: study.append_result writes whole lines under an exclusive lock,
    # so a reader never sees a half-written record while a batch is running.
    with open(results_jsonl) as f:
        fcntl.flock(f, fcntl.LOCK_SH)
        try:
            text = f.read()
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)
    for line in text.splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if r["tag"] != tag or r["strategy"] != strategy:
            continue
        seed = int(r["seed"])
        if seed in recs:
            raise ValueError(f"duplicate results record for {tag} {strategy} seed {seed}")
        recs[seed] = r
    return recs


def analyze_run(path: Path, probes: np.ndarray, seed: int, args) -> dict | str:
    lin = load_lineage(path)
    born = lin["born_step"]
    eligible = (lin["generation"] > 0) & (born >= args.start) & (born < args.end)
    edges = window_edges(args.start, args.end, args.window)
    rng = np.random.default_rng([args.seed, seed])
    picks = subsample_windows(np.where(eligible, born, -1), edges, args.window, args.n_sub, rng)
    if picks is None:
        return "excluded_low_births"
    idx = np.concatenate(picks)
    desc = descriptors(lin["weights"][idx], lin["bias"][idx], probes).astype(np.float32)
    return window_metrics(desc, len(edges), edges, args.late, args.final, args.n_perm, rng)


def analyze_batch(batch_dir: Path, tags: tuple[str, str], args) -> dict:
    """Every run in results.jsonl for each (tag, strategy) gets a metrics dict or
    an explicit exclusion reason."""
    probes = probe_observations()
    out = {"n_probes": int(len(probes)), "arms": {}}
    for tag in tags:
        runs = {}
        for seed, rec in sorted(run_records(batch_dir / "results.jsonl", tag, args.strategy).items()):
            path = batch_dir / "carnivore_lineage" / f"{tag}_{args.strategy}_seed{seed}.csv"
            if rec["end_reason"] != "budget" or rec["end_step"] < args.end:
                runs[seed] = f"excluded_incomplete_{rec['end_reason']}"
            elif not path.exists():
                runs[seed] = "excluded_missing_lineage"
            else:
                runs[seed] = analyze_run(path, probes, seed, args)
        out["arms"][tag] = runs
    return out


def mann_whitney_greater(x: list[float], y: list[float]) -> float:
    from scipy.stats import mannwhitneyu
    return float(mannwhitneyu(x, y, alternative="greater").pvalue)


def summarize(result: dict, selected: str, neutral: str) -> dict:
    """Confirmatory hypothesis is OPEN only (one-sided, selected > neutral)."""
    def usable(tag):
        return [m for m in result["arms"][tag].values()
                if isinstance(m, dict) and np.isfinite(m["excess_late"]) and np.isfinite(m["excess_final"])]
    sel, neu = usable(selected), usable(neutral)
    exclusions = {}
    for tag in (selected, neutral):
        for m in result["arms"][tag].values():
            if isinstance(m, dict):
                if np.isfinite(m["excess_late"]) and np.isfinite(m["excess_final"]):
                    continue
                m = "excluded_nonfinite_excess"
            exclusions.setdefault(tag, {}).setdefault(m, 0)
            exclusions[tag][m] += 1
    summary = {"n_selected": len(sel), "n_neutral": len(neu), "exclusions": exclusions}
    if len(sel) < MIN_USABLE_RUNS or len(neu) < MIN_USABLE_RUNS:
        summary["verdict"] = "INSUFFICIENT_DATA"
        return summary
    s_late, n_late = [m["excess_late"] for m in sel], [m["excess_late"] for m in neu]
    s_fin, n_fin = [m["excess_final"] for m in sel], [m["excess_final"] for m in neu]
    med_s, med_n = float(np.median(s_late)), float(np.median(n_late))
    summary.update({
        "median_excess_late_selected": med_s,
        "median_excess_late_neutral": med_n,
        "median_excess_final_selected": float(np.median(s_fin)),
        "median_excess_final_neutral": float(np.median(n_fin)),
        "excess_ratio_selected_over_neutral": med_s / med_n if med_n > 0 else float("nan"),
        "p_late_selected_greater": mann_whitney_greater(s_late, n_late),
        "p_final_selected_greater": mann_whitney_greater(s_fin, n_fin),
        "frac_selected_excess_late_above_1.25": float(np.mean(np.array(s_late) > 1.25)),
        "median_return_ratio_selected": float(np.nanmedian([m["return_ratio"] for m in sel])),
        "median_return_ratio_neutral": float(np.nanmedian([m["return_ratio"] for m in neu])),
        "median_net_displacement_selected": float(np.median([m["net_displacement"] for m in sel])),
        "median_net_displacement_neutral": float(np.median([m["net_displacement"] for m in neu])),
    })
    open_ = (summary["p_late_selected_greater"] < 0.05 and summary["p_final_selected_greater"] < 0.05
             and np.isfinite(summary["excess_ratio_selected_over_neutral"])
             and summary["excess_ratio_selected_over_neutral"] >= 1.25)
    summary["verdict"] = "OPEN" if open_ else "NOT_SHOWN"
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--batch-dir", type=Path, required=True)
    p.add_argument("--selected-tag", required=True)
    p.add_argument("--neutral-tag", required=True)
    p.add_argument("--strategy", default="ERL")
    p.add_argument("--start", type=int, default=20_000)
    p.add_argument("--end", type=int, default=60_000)
    p.add_argument("--window", type=int, default=2_000)
    p.add_argument("--late", type=int, default=40_000)
    p.add_argument("--final", type=int, default=50_000)
    p.add_argument("--n-sub", type=int, default=300)
    p.add_argument("--n-perm", type=int, default=20)
    p.add_argument("--seed", type=int, default=12345)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    result = analyze_batch(args.batch_dir, (args.selected_tag, args.neutral_tag), args)
    result["summary"] = summarize(result, args.selected_tag, args.neutral_tag)
    result["args"] = {k: str(v) for k, v in vars(args).items()}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=1))
    print(json.dumps(result["summary"], indent=1))


if __name__ == "__main__":
    main()
