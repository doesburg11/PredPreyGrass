"""Descriptive add-on to step 2c (not part of its registered verdict):
offspring skew among predators with and without evolved aging.

Single PPG episodes (CT-05 frozen policies, traits from CT-05's fixed pool,
as ppg_aging.AgingEnv). Two arms per 2c seed, paired by reset seed:
  AGED      aging genomes drawn per locus from that 2c run's final
            frequencies (pooled over islands; loci independent), inherited
            with mutation, senescence after each step as in ppg_aging.
  NO_AGING  same episode, no senescence.
Founders start at age 0 in both arms (2c founders carry ages; a stated
simplification). Per episode and species: offspring per animal over every
animal present at any time in the episode (newborns included, 0 if none),
then index of dispersion (var/mean), Gini, share of births by the top 10%
of parents, and the share of founders alive at the episode end.

    python -m ...eco_evolutionary_aging.measure_skew run <2c_ppg_dir> <out> [--episodes 50] [--workers 8]
    python -m ...eco_evolutionary_aging.measure_skew analyze <out>
"""

import argparse
import json
import os
import pickle
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from predpreygrass.evolutionary.continuous_space.eco_evolutionary_aging.ppg_aging import SPECIES, PPGAgingConfig, _env_class, make_genome

ARMS = ("AGED", "NO_AGING")
SEEDS_2C = (0, 1, 2, 3)


def skew_stats(offspring):
    """offspring: counts per animal (all animals present, zeros included)."""
    x = np.sort(np.asarray(offspring, dtype=float))
    n = len(x)
    if n == 0:
        return {"n": 0, "births": 0, "mean": np.nan, "dispersion": np.nan, "gini": np.nan, "top10_share": np.nan, "parents": 0}
    total = x.sum()
    mean = x.mean()
    if total == 0:
        return {"n": n, "births": 0, "mean": 0.0, "dispersion": np.nan, "gini": np.nan, "top10_share": np.nan, "parents": 0}
    gini = float((2 * np.arange(1, n + 1) - n - 1) @ x / (n * total))
    k = max(1, int(np.ceil(0.1 * n)))
    return {
        "n": n,
        "births": int(total),
        "mean": float(mean),
        "dispersion": float(x.var(ddof=1) / mean) if n > 1 else np.nan,
        "gini": gini,
        "top10_share": float(x[-k:].sum() / total),
        "parents": int((x > 0).sum()),
    }


def sample_genomes(freqs, n, rng):
    f = np.nan_to_num(np.asarray(freqs, dtype=float), nan=0.0)
    return rng.random((n, len(f))) < f


def play_episode(env, modules, generator, genome, freqs, aging, reset_seed, rng, sample_actions):
    obs, _ = env.reset(seed=reset_seed)
    founders = {a.id for a in env.predators + env.prey}
    g, age, species, kids = {}, {}, {}, {}
    for s, animals in (("predator", env.predators), ("prey", env.prey)):
        G = sample_genomes(freqs[s], len(animals), rng)
        for i, a in enumerate(animals):
            g[a.id], age[a.id], species[a.id], kids[a.id] = G[i], 0, s, 0
    decisions = 0
    while env.predators and env.prey:
        before = {a.id for a in env.predators + env.prey}
        for aid in before:
            age[aid] += 1
        obs, _, terms, truncs, infos = env.step(sample_actions(modules, obs, generator, env))
        decisions += 1
        for a in env.predators + env.prey:
            if a.id not in before:  # newborn, in birth order
                parent = infos[a.id]["parent"]
                kids[parent] += 1
                g[a.id] = genome.inherit(g[parent][None], rng)[0]
                age[a.id], species[a.id], kids[a.id] = 0, a.species, 0
        ended = bool(terms.get("__all__") or truncs.get("__all__"))
        if aging:
            olds = [a.id for a in env.predators + env.prey if a.id in before]
            if olds:
                p = genome.survival_prob(np.array([g[i] for i in olds]), np.array([age[i] for i in olds]))
                dead = [i for i, d in zip(olds, rng.random(len(olds)) >= p) if d]
                env.remove_senescent(dead)
        if ended or not env.predators or not env.prey:
            break
        obs = env._observations()
    alive = {a.id for a in env.predators + env.prey}
    out = {"decisions": decisions}
    for s in SPECIES:
        ids = [i for i in species if species[i] == s]
        st = skew_stats([kids[i] for i in ids])
        f_s = [i for i in founders if species[i] == s]
        st["founders_alive_at_end"] = float(np.mean([i in alive for i in f_s])) if f_s else np.nan
        out[s] = st
    return out


def _job(args):
    import torch

    from predpreygrass.evolutionary.continuous_space.eco_evolutionary_continuous_traits.checkpoints import checkpoint_env_config, load_gene_pool, load_modules
    from predpreygrass.evolutionary.continuous_space.eco_evolutionary_continuous_traits.tournament import sample_actions

    src, seed2c, arm, episodes = args
    torch.set_num_threads(1)
    with open(Path(src) / f"ppg_aging_s{seed2c}.pkl", "rb") as f:
        res = pickle.load(f)
    cfg = PPGAgingConfig(**res["config"])
    genome = make_genome(cfg)
    if not (np.array_equal(genome.activation_age, res["activation_age"]) and np.allclose(genome.hazard, res["hazard"])):
        raise SystemExit("genome architecture differs from the 2c run")
    freqs = {s: res["species"][s]["final_freqs"] for s in SPECIES}
    env = _env_class()(checkpoint_env_config(cfg.checkpoint))
    pool = load_gene_pool(cfg.checkpoint)
    env.fixed_pool = {s: np.asarray(pool[s]) for s in SPECIES}
    env.freeze_gene_pool = True
    modules = load_modules(cfg.checkpoint)
    rows = []
    for e in range(episodes):
        reset_seed = 10_000 * seed2c + e  # same episode starts in both arms
        env.trait_rng = np.random.default_rng([seed2c, e, 1])
        rng = np.random.default_rng([seed2c, e, 2])
        generator = torch.Generator().manual_seed(seed2c * 100_000 + e)
        rows.append(play_episode(env, modules, generator, genome, freqs, arm == "AGED", reset_seed, rng, sample_actions))
    return seed2c, arm, rows


def run(src, out, episodes, workers):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    jobs = [(src, s, arm, episodes) for s in SEEDS_2C for arm in ARMS]
    with get_context("spawn").Pool(workers) as pool:
        for seed2c, arm, rows in pool.imap_unordered(_job, jobs):
            (out / f"{arm}_s{seed2c}.json").write_text(json.dumps(rows, default=float) + "\n")
            print("done", arm, seed2c, flush=True)


def analyze(out):
    out = Path(out)
    keys = ("mean", "dispersion", "gini", "top10_share", "founders_alive_at_end", "parents", "n")
    summary = {}
    for s in SPECIES:
        summary[s] = {}
        for arm in ARMS:
            per_seed = {}
            for seed2c in SEEDS_2C:
                p = out / f"{arm}_s{seed2c}.json"
                if not p.exists():
                    continue
                rows = json.loads(p.read_text())
                per_seed[seed2c] = {k: float(np.nanmean([r[s][k] for r in rows])) for k in keys}
            summary[s][arm] = per_seed
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    r = sub.add_parser("run")
    r.add_argument("src")
    r.add_argument("out")
    r.add_argument("--episodes", type=int, default=50)
    r.add_argument("--workers", type=int, default=8)
    a = sub.add_parser("analyze")
    a.add_argument("out")
    args = parser.parse_args()
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(name, "1")
    if args.command == "run":
        run(args.src, args.out, args.episodes, args.workers)
    else:
        analyze(args.out)


if __name__ == "__main__":
    main()
