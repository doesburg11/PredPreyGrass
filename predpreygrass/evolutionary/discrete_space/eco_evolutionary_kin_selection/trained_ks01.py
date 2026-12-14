"""KS-01 with the base environment's trained policies (PREREG_TRAINED_KS01.md): does a direct advantage beat drift?"""
import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np

from .analysis import describe, summary
from .simulation import run, run_jobs
from .trained_policies import POLICIES, load, module_dir, sampled_actions

STEPS, FIRST_SEED, SEEDS_PER_POLICY = 1000, 100, 40
MIN_CHANCE, MIN_POLICIES, ALPHA = 0.20, 4, 0.05
DESCRIBED = ("episode_end", "prey", "predators", "births", "lineages", "births_per_100_gap", "deaths_per_100_gap",
             "founder_offspring_gap")


def seeds_of(training_seed, first_seed=FIRST_SEED, n=SEEDS_PER_POLICY):
    """Every policy has its own seeds, so that no two pairs share a starting world or random numbers."""
    start = first_seed + n * POLICIES.index(training_seed)
    return range(start, start + n)


def compact(record):
    """What is kept of a run: the measures at the episode end and every tenth step of the numbers."""
    end = record["episode_end"]
    rows = record["rows"][: end + 1]
    freq = [x["allele_frequency"] for x in rows]
    return dict(episode_end=end, end_reason=record["end_reason"], prey_ids_exhausted=record["prey_ids_exhausted"],
                # the last frequency while prey were alive, so that no run is dropped
                final_frequency=[f for f in freq if f is not None][-1],
                step_one_allele_left=next((t for t, f in enumerate(freq) if f in (0, 1)), None),
                at_end=summary(record, end),
                every_10=[[x["step"], x["prey"], x["predators"], x["allele_frequency"]] for x in rows[::10]])


def _job(job):
    runs_dir, training_seed, seed, treatment, steps = job
    out = run(seed, steps, selection=treatment, continue_after_end=False,
              choose_actions=sampled_actions(load(runs_dir, training_seed)))
    return dict(training_seed=training_seed, seed=seed, treatment=treatment, steps=steps, **compact(out))


def differences(runs, measure):
    """{policy: [treatment minus control per seed]}; pairs with an undefined value are left out."""
    by = {(r["training_seed"], r["seed"], r["treatment"]): measure(r) for r in runs}
    out = {}
    for k, s, arm in sorted(by):
        if arm and None not in (by[k, s, False], by[k, s, True]):
            out.setdefault(k, []).append(by[k, s, True] - by[k, s, False])
    return out


def sign_flip_p(d, n=200_000, seed=0):
    """Two-sided paired sign-flip test on the mean, n random flips (too many pairs to list all)."""
    d, rng = np.asarray(d, float), np.random.default_rng(seed)
    hits = sum(int((np.abs((rng.integers(0, 2, (m, len(d))) * 2 - 1) @ d) >= abs(d.sum()) - 1e-9).sum())
               for m in [2000] * (n // 2000))
    return (hits + 1) / (n + 1)


def chance_of_success(d, n=SEEDS_PER_POLICY, draws=20_000, seed=0):
    """Chance that the test is met if the remaining pairs of each policy are like its pairs so far (resampled from
    them). The sign-flip test is replaced by its normal approximation."""
    rng = np.random.default_rng(seed)
    total, squares, positive = np.zeros(draws), np.zeros(draws), np.zeros(draws)
    for v in d.values():
        v = np.asarray(v, float)
        new = v[rng.integers(0, len(v), (draws, n - len(v)))]
        s = v.sum() + new.sum(axis=1)
        total += s
        squares += (v**2).sum() + (new**2).sum(axis=1)
        positive += s > 0
    return float(np.mean((total > 1.96 * np.sqrt(squares)) & (positive >= MIN_POLICIES)))


def analyse(runs, stopped=False):
    pairs = sorted((r["training_seed"], r["seed"], r["treatment"], r["steps"]) for r in runs)
    if len({x[:3] for x in pairs}) != len(pairs) or {x[:2] for x in pairs if x[2]} != {x[:2] for x in pairs if not x[2]}:
        raise ValueError("runs are doubled or not in pairs")
    d = differences(runs, lambda r: r["final_frequency"])
    pooled = [x for v in d.values() for x in v]
    p, mean = sign_flip_p(pooled), float(np.mean(pooled))
    positive = int(sum(np.mean(v) > 0 for v in d.values()))
    n = SEEDS_PER_POLICY // 2 if stopped else SEEDS_PER_POLICY
    if pairs != sorted((k, s, arm, STEPS) for k in POLICIES for s in seeds_of(k)[:n] for arm in (False, True)):
        verdict = "not the registered design"
    elif any(r["prey_ids_exhausted"] for r in runs):
        verdict = "invalid"
    elif stopped:
        verdict = "not met (stopped halfway)"
    else:
        verdict = "met" if p < ALPHA and mean > 0 and positive >= MIN_POLICIES else "not met"
    arms = {}
    for arm in (False, True):
        mine = [r for r in runs if r["treatment"] == arm]
        arms["treatment" if arm else "control"] = dict(
            runs=len(mine), end_reasons=Counter(r["end_reason"] for r in mine),
            final_frequency=describe([r["final_frequency"] for r in mine]),
            only_allele_1_left=sum(r["final_frequency"] == 1 for r in mine),
            only_allele_0_left=sum(r["final_frequency"] == 0 for r in mine),
            step_one_allele_left=describe([r["step_one_allele_left"] for r in mine]),
            **{m: describe([r[m] if m == "episode_end" else r["at_end"][m] for r in mine]) for m in DESCRIBED})
    return dict(verdict=verdict, difference=describe(pooled), p=p, policies_positive=positive,
                by_policy={k: describe(v) for k, v in d.items()}, arms=arms,
                described_differences={m: describe([x for v in differences(
                    runs, lambda r, m=m: r[m] if m == "episode_end" else r["at_end"][m]).values() for x in v])
                    for m in DESCRIBED})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs-dir", required=True, help="base_environment_discrete/runs (not in git)")
    p.add_argument("--steps", type=int, default=STEPS)
    p.add_argument("--seeds", type=int, default=SEEDS_PER_POLICY, help="per policy")
    p.add_argument("--first-seed", type=int, default=FIRST_SEED)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--output", required=True, help="new folder")
    args = p.parse_args()
    out = Path(args.output)
    out.mkdir(parents=True)
    registered = (args.steps, args.first_seed, args.seeds) == (STEPS, FIRST_SEED, SEEDS_PER_POLICY)
    runs, stopped, middle = [], False, args.seeds // 2
    for half in (slice(0, middle), slice(middle, None)):
        new = run_jobs(_job, [(args.runs_dir, k, s, arm, args.steps) for k in POLICIES
                              for s in seeds_of(k, args.first_seed, args.seeds)[half] for arm in (False, True)], args.workers)
        runs += new
        with open(out / "ks01_trained.jsonl", "a") as f:
            f.writelines(json.dumps(r) + "\n" for r in new)
        if len(runs) < 2 * len(POLICIES) * args.seeds:
            d = differences(runs, lambda r: r["final_frequency"])
            halfway = dict(difference=float(np.mean([x for v in d.values() for x in v])),
                           chance_of_success=chance_of_success(d, args.seeds))
            print("halfway:", len(runs), "runs,", halfway, flush=True)
            if registered and halfway["chance_of_success"] < MIN_CHANCE:
                stopped = True
                break
    result = dict(analyse(runs, stopped), halfway=halfway, stopped_at_interim=stopped, checkpoint_sha256={
        k: {s: hashlib.sha256((module_dir(args.runs_dir, k) / f"{s}_policy" / "module_state.pkl").read_bytes()).hexdigest()
            for s in ("predator", "prey")} for k in POLICIES})
    (out / "ks01_trained_summary.json").write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
