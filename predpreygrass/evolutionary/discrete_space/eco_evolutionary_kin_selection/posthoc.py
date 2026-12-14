"""Checks chosen AFTER the results were seen (RESULTS.md, "After the fact"). No verdict depends on them."""
import argparse
import gzip
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from .analysis import describe, fmt
from .simulation import KinEnvironment, POLICY_STREAM, config_env, metrics, policy

DATA = Path(__file__).parent / "data"


def load(experiment, data):
    with gzip.open(Path(data) / f"{experiment.lower().replace('-', '')}.jsonl.gz", "rt") as f:
        return {(r["seed"], r["treatment"]): r for r in map(json.loads, f)}


def matched_time(runs, measure):
    """Paired difference at the earlier of the two episode ends of each pair: same step in both arms."""
    d = []
    for s in sorted({s for s, _ in runs}):
        t = min(runs[s, False]["episode_end"], runs[s, True]["episode_end"])
        a, b = (runs[s, arm]["rows"][t][measure] for arm in (False, True))
        if a is not None and b is not None:
            d.append(b - a)
    return describe(d)


def window_gaps(run, kind, width=100):
    """Allele 1 minus allele 0 in events per 100 prey-steps, taken within windows of `width` steps, then averaged."""
    rows, gaps = run["rows"], []
    for start in range(0, len(rows) - width, width):
        rate = []
        for g in (0, 1):
            steps = sum(r["prey"] * (r["allele_frequency"] if g else 1 - r["allele_frequency"])
                        for r in rows[start: start + width])
            events = sum(rows[start + width][k][g] - rows[start][k][g] for k in kind)
            rate.append(100 * events / steps if steps > 0 else None)
        if None not in rate:
            gaps.append(rate[1] - rate[0])
    return float(np.mean(gaps))


def grass_use(job):
    """Replays a run (and checks it against the stored one): where prey stand after each step, by allele."""
    seed, selection, stored = job
    env = KinEnvironment(dict(config_env, max_steps=1000), selection=selection)
    obs, _ = env.reset(seed=seed)
    rng = np.random.default_rng([seed, POLICY_STREAM])
    grass = set(env.grass_positions.values())
    # allele x (steps survived by prey already present, of these on a grass cell, stayed on the same grass cell)
    count = np.zeros((2, 3))
    for t in range(1, 1001):
        before = dict(env.prey_positions)
        obs, *_ = env.step({a: policy(env, a, obs[a], rng) for a in env.agents if a in env.agent_positions})
        assert metrics(env) == stored[t]
        for a, p in env.prey_positions.items():
            if a in before:
                count[env.records[a][2]] += (1, p in grass, p in grass and before[a] == p)
    return count


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", default=DATA, help="folder with ks01.jsonl.gz and ks02.jsonl.gz")
    p.add_argument("--workers", type=int, default=1)
    args = p.parse_args()
    ks01, ks02 = load("KS-01", args.data), load("KS-02", args.data)
    print("matched time, KS-01 allele frequency:", fmt(matched_time(ks01, "allele_frequency")))
    print("matched time, KS-01 prey:", fmt(matched_time(ks01, "prey")))
    print("matched time, KS-02 local relatedness:", fmt(matched_time(ks02, "local_relatedness")))
    for name, kind in (("births", ["births_by_allele"]), ("deaths", ["starved_by_allele", "caught_by_allele"])):
        for arm in (False, True):
            gaps = [window_gaps(ks01[s, arm], kind) for s in range(20)]
            print(f"KS-01 within 100-step windows, {name} gap, treatment={arm}:", fmt(describe(gaps)))
    jobs = [(s, arm, ks01[s, arm]["rows"]) for arm in (False, True) for s in range(20)]
    with ProcessPoolExecutor(args.workers) as pool:
        counts = list(pool.map(grass_use, jobs))
    for arm in (0, 1):
        for g in (0, 1):
            c = np.array(counts[arm * 20:(arm + 1) * 20])[:, g]
            print(f"KS-01 treatment={bool(arm)} allele {g}: share of survived prey-steps on a grass cell",
                  fmt(describe(c[:, 1] / c[:, 0])), "| stayed on the same grass cell", fmt(describe(c[:, 2] / c[:, 0])))


if __name__ == "__main__":
    main()
