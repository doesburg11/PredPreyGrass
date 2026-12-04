"""Step 2a: how animals live and die in continuous PPG, before any aging gene.

Plays episodes of eco_evolutionary_continuous_traits with the frozen policies
of one checkpoint (default: CT-05's final checkpoint) and that checkpoint's
gene pool, held fixed. Nothing evolves and nothing is trained. Every animal's
life is logged in decisions (one env.step, up to action_repeat physics steps;
about one PPG grid step), the age unit for step 2:

- birth and end decision, and how its life ended: ``caught`` (prey),
  ``starved``, or ``censored`` (alive when the episode ended);
- energy and energy rank among its living conspecifics at its last decision
  before death (condition dependence of each cause);
- each birth's parent, as the parent's age at the birth (step 2d);
- per decision: population sizes and whether each species sat at its
  population cap (births blocked: density regulation acting on births).

    python -m predpreygrass.evolutionary.continuous_space.eco_evolutionary_aging.measure_ppg \\
        run <out> [--episodes 64] [--workers 8] [--checkpoint <dir>]
    python -m predpreygrass.evolutionary.continuous_space.eco_evolutionary_aging.measure_ppg analyze <out>
"""

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np

SPECIES = ("predator", "prey")
CT05 = (
    "/home/doesburg/Projects/PredPreyGrass/predpreygrass/evolutionary/continuous_space/"
    "eco_evolutionary_continuous_traits/runs/eco_evolutionary_continuous_traits_2026-10-16_20-53-30_161103/checkpoint"
)


def _rank(value, others):
    """Share of others strictly below value plus half the ties, in [0, 1]
    (0.5 expected if value is a random draw from others)."""
    others = np.asarray(others, dtype=float)
    if len(others) == 0:
        return None
    return float((np.sum(others < value) + 0.5 * np.sum(others == value)) / len(others))


def play(env, modules, seed):
    """One episode; returns (lives, per-decision rows)."""
    import torch

    from predpreygrass.evolutionary.continuous_space.eco_evolutionary_continuous_traits.tournament import sample_actions

    generator = torch.Generator().manual_seed(seed)
    obs, _ = env.reset(seed=seed)
    caps = {s: env.max_population[s] for s in SPECIES}
    living = {a.id: a for a in env.predators + env.prey}
    lives = {a.id: {"species": a.species, "birth": 0, "founder": True, "births": []} for a in living.values()}
    decision, rows = 0, []
    while True:
        # Species and energy of every living animal before this decision.
        before = {aid: (a.species, a.energy) for aid, a in living.items()}
        obs, _, terms, truncs, infos = env.step(sample_actions(modules, obs, generator, env))
        decision += 1
        now = {a.id: a for a in env.predators + env.prey}
        for aid in now.keys() - living.keys():  # born during this decision
            lives[aid] = {"species": now[aid].species, "birth": decision, "founder": False, "births": []}
            # The parent's age at this birth (step 2d).
            parent = lives[infos[aid]["parent"]]
            parent["births"].append(decision - parent["birth"])
        for aid in living.keys() - now.keys():  # died during this decision
            life = lives[aid]
            starved = bool(infos.get(aid, {}).get("starved"))
            life["end"] = decision
            life["cause"] = "starved" if starved else "caught"
            life["energy"] = before[aid][1]
            others = [e for oid, (sp, e) in before.items() if sp == life["species"] and oid != aid]
            life["energy_rank"] = _rank(before[aid][1], others)
        living = now
        rows.append(
            {
                "decision": decision,
                "predators": len(env.predators),
                "prey": len(env.prey),
                "predator_at_cap": len(env.predators) >= caps["predator"],
                "prey_at_cap": len(env.prey) >= caps["prey"],
            }
        )
        if terms["__all__"] or truncs["__all__"]:
            break
        obs = {a: o for a, o in obs.items() if not (terms.get(a) or truncs.get(a))}
    for aid in living:
        lives[aid].update(end=decision, cause="censored", energy=living[aid].energy, energy_rank=None)
    return lives, rows, decision


def worker(task):
    import torch

    from predpreygrass.evolutionary.continuous_space.eco_evolutionary_continuous_traits.checkpoints import (
        checkpoint_env_config,
        load_gene_pool,
        load_modules,
        use_gene_pool,
    )
    from predpreygrass.evolutionary.continuous_space.eco_evolutionary_continuous_traits.environment import PredPreyGrassContinuous

    k, checkpoint, out, episodes, seed_base = task
    torch.set_num_threads(1)
    env = PredPreyGrassContinuous(checkpoint_env_config(checkpoint))
    use_gene_pool(env, load_gene_pool(checkpoint))
    modules = load_modules(checkpoint)
    path = Path(out) / f"worker_{k}.jsonl"
    with open(path, "w", encoding="utf-8") as f:
        for e in episodes:
            lives, rows, decisions = play(env, modules, seed=seed_base + e)
            outcome = "time_limit" if env.predators and env.prey else ("prey_extinct" if env.predators else ("predators_extinct" if env.prey else "both_extinct"))
            f.write(json.dumps({"episode": e, "decisions": decisions, "outcome": outcome, "lives": list(lives.values()), "rows": rows}) + "\n")
            f.flush()
    return k


def run(out, episodes, workers, checkpoint, seed_base=1000):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "settings.json").write_text(json.dumps({"checkpoint": checkpoint, "episodes": episodes, "workers": workers, "seed_base": seed_base}, indent=2) + "\n")
    tasks = [(k, checkpoint, str(out), list(range(k, episodes, workers)), seed_base) for k in range(workers)]
    with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as pool:
        for k in pool.map(worker, tasks):
            print(f"worker {k} done", flush=True)


def kaplan_meier(durations, observed, max_age):
    """l(x) for x = 0..max_age with right-censoring (an animal censored at age
    a counts as at risk up to and including a)."""
    durations = np.asarray(durations, dtype=int)
    observed = np.asarray(observed, dtype=bool)
    deaths = np.bincount(durations[observed], minlength=max_age + 2)[: max_age + 1]
    leaving = np.bincount(np.minimum(durations, max_age + 1), minlength=max_age + 2)
    at_risk = len(durations) - np.concatenate([[0], np.cumsum(leaving)[:-1]])[: max_age + 1]
    q = np.divide(deaths, at_risk, out=np.zeros(max_age + 1), where=at_risk > 0)
    return np.cumprod(1 - q), at_risk


def analyze(out):
    out = Path(out)
    episodes = [json.loads(line) for p in sorted(out.glob("worker_*.jsonl")) for line in p.open()]
    summary = {"episodes": len(episodes), "outcomes": {}, "decisions_per_episode": {}}
    for e in episodes:
        summary["outcomes"][e["outcome"]] = summary["outcomes"].get(e["outcome"], 0) + 1
    lengths = np.array([e["decisions"] for e in episodes])
    summary["decisions_per_episode"] = {"mean": float(lengths.mean()), "min": int(lengths.min()), "max": int(lengths.max())}
    max_age = int(lengths.max())
    curves = {}
    for s in SPECIES:
        lives = [life for e in episodes for life in e["lives"] if life["species"] == s]
        born = [life for life in lives if not life["founder"]]
        entry = {"animals": len(lives), "born_in_episode": len(born)}
        for group, sample in (("all", lives), ("born", born)):
            ages = np.array([life["end"] - life["birth"] for life in sample])
            causes = np.array([life["cause"] for life in sample])
            observed = causes != "censored"
            lx, at_risk = kaplan_meier(ages, observed, max_age)
            curves[f"{s}_{group}"] = lx
            g = {
                "n": len(sample),
                "cause_share": {c: float(np.mean(causes == c)) for c in ("caught", "starved", "censored")},
                "median_age_at_death": float(np.median(ages[observed])) if observed.any() else None,
                "mean_age_at_death": float(np.mean(ages[observed])) if observed.any() else None,
                "km_l": {str(x): float(lx[x]) for x in (10, 25, 50, 100, 200, 300, 500, 750) if x <= max_age},
            }
            for level in (0.5, 0.1, 0.01):
                below = np.flatnonzero(lx <= level)
                g[f"age_l_{level}"] = int(below[0]) if len(below) else None
            g["min_at_risk_at_age_l_0.01"] = int(at_risk[g["age_l_0.01"]]) if g["age_l_0.01"] is not None else None
            entry[group] = g
        for cause in ("caught", "starved"):
            ranks = [life["energy_rank"] for life in lives if life["cause"] == cause and life["energy_rank"] is not None]
            if ranks:
                entry[f"{cause}_energy_rank"] = {"n": len(ranks), "mean": float(np.mean(ranks)), "share_bottom_quarter": float(np.mean(np.array(ranks) < 0.25))}
        summary[s] = entry
        rows = [r for e in episodes for r in e["rows"]]
        summary[s]["share_decisions_at_cap"] = float(np.mean([r[f"{s}_at_cap"] for r in rows]))
        pops = np.array([r["predators" if s == "predator" else "prey"] for r in rows])
        summary[s]["population"] = {"mean": float(pops.mean()), "p10": float(np.percentile(pops, 10)), "p90": float(np.percentile(pops, 90))}
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    np.savez(out / "survivorship.npz", **curves)
    _plot(out, curves, max_age)
    print(json.dumps(summary, indent=2))


def _plot(out, curves, max_age):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 4.5))
    colors = {"predator": "tab:red", "prey": "tab:blue"}
    for key, lx in curves.items():
        s, group = key.split("_")
        ax.plot(np.arange(len(lx)), np.maximum(lx, 1e-4), color=colors[s], ls="-" if group == "born" else ":", label=f"{s} ({'born in episode' if group == 'born' else 'all, incl. founders'})")
    ax.set_yscale("log")
    ax.set_ylim(1e-3, 1.05)
    ax.set_xlabel("age (decisions)")
    ax.set_ylabel("l(x), Kaplan-Meier (censored at episode end)")
    ax.set_title("Step 2a: survivorship in continuous PPG (CT-05, frozen)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "step2a_survivorship.png", dpi=120)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    r = sub.add_parser("run")
    r.add_argument("out")
    r.add_argument("--episodes", type=int, default=64)
    r.add_argument("--workers", type=int, default=8)
    r.add_argument("--checkpoint", default=CT05)
    r.add_argument("--seed-base", type=int, default=1000, help="episode e uses seed seed_base + e (step 2a: 1000, step 2d: 2000)")
    a = sub.add_parser("analyze")
    a.add_argument("out")
    args = parser.parse_args()
    if args.command == "run":
        for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
            os.environ.setdefault(name, "1")
        run(args.out, args.episodes, args.workers, args.checkpoint, args.seed_base)
    else:
        analyze(args.out)


if __name__ == "__main__":
    main()
