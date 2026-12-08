"""The mixed-family screen (RESULTS.md, section 3): does a family that
gives grow at the expense of families that do not, with frozen policies?

As the give screen (give_screen.py), but in every episode only one of the
three families, the marked family (seed modulo 3), gives by the rule; the
other two never give. In the reference arm (never) nobody gives, and the
same family is marked. The measure is the marked family's share of the
predators alive at the end of the episode.

    python -m predpreygrass.non_evolutionary.continuous_space.family_reward_continuous.analysis.give_mixed \\
        --name mixed --seed 7000 --episodes 400 --workers 8
"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from predpreygrass.non_evolutionary.continuous_space.family_reward_continuous.analysis.give_screen import (
    BE01,
    MAX_COEXISTENCE_LOSS,
    RESAMPLES,
    RESULTS,
    WORLD,
    gives,
)

FAMILIES = WORLD["family_predator_count"]
RULES = ("never", "rescue", "hungrier")
MIN_GAIN = 0.10  # H1: the marked family's share at least 10% above the reference's


def play(job):
    """One episode; returns its record."""
    checkpoint, rule, seed = job
    import torch

    from predpreygrass.non_evolutionary.continuous_space.family_reward_continuous.checkpoints import (
        checkpoint_env_config,
        load_modules,
    )
    from predpreygrass.non_evolutionary.continuous_space.family_reward_continuous.environment import (
        MOVES,
        PredPreyGrassContinuous,
    )
    from predpreygrass.non_evolutionary.continuous_space.family_reward_continuous.eval import select_actions

    torch.set_num_threads(1)
    env = PredPreyGrassContinuous(dict(checkpoint_env_config(checkpoint), **WORLD))
    modules = load_modules(checkpoint)
    generator = torch.Generator().manual_seed(seed)
    obs, _ = env.reset(seed=seed)
    marked = seed % FAMILIES
    family = {}  # every predator that ever lived -> its family
    births = [0] * FAMILIES
    starved = [0] * FAMILIES
    while True:
        family.update((predator.id, predator.family) for predator in env.predators)
        actions = select_actions(modules, {agent: obs[agent] for agent in env.active}, generator, True)
        for predator in env.predators:
            if predator.family == marked and predator.id in actions and gives(env, predator, rule):
                actions[predator.id] += MOVES
        obs, _, terms, truncs, infos = env.step(actions)
        for agent, info in infos.items():
            if not agent.startswith("predator"):
                continue
            if info.get("born"):
                family[agent] = info["family"]
            births[family[agent]] += info.get("births", 0)
            starved[family[agent]] += bool(info.get("starved"))
        if terms["__all__"] or truncs["__all__"]:
            break
    alive = [sum(1 for predator in env.predators if predator.family == f) for f in range(FAMILIES)]
    return {
        "seed": seed,
        "marked": marked,
        "physics_steps": env.time_step,
        "coexist": bool(env.predators and env.prey),
        "alive": alive,
        "births": births,
        "starved": starved,
        "energy_given": env.energy_given,
    }


def share(row):
    """The marked family's share of the predators alive at the end; one
    in FAMILIES if no predator is left."""
    total = sum(row["alive"])
    return row["alive"][row["marked"]] / total if total else 1.0 / FAMILIES


def summary(rows):
    def of_marked(key):
        return float(np.mean([r[key][r["marked"]] for r in rows]))

    def of_others(key):
        return float(np.mean([(sum(r[key]) - r[key][r["marked"]]) / (FAMILIES - 1) for r in rows]))

    return {
        "episodes": len(rows),
        "coexist": sum(r["coexist"] for r in rows),
        "predators_extinct": sum(not sum(r["alive"]) for r in rows),
        "mean_physics_steps": float(np.mean([r["physics_steps"] for r in rows])),
        "marked_share": float(np.mean([share(r) for r in rows])),
        "marked_extinct": sum(r["alive"][r["marked"]] == 0 for r in rows),
        "alive_marked": of_marked("alive"),
        "alive_per_other_family": of_others("alive"),
        "births_marked": of_marked("births"),
        "births_per_other_family": of_others("births"),
        "starved_marked": of_marked("starved"),
        "starved_per_other_family": of_others("starved"),
        "energy_given_per_episode": float(np.mean([r["energy_given"] for r in rows])),
    }


def gain(reference, rows, rng, resamples=RESAMPLES):
    """Relative gain of the marked family's mean share over the reference,
    with a 95% bootstrap interval (seeds resampled, the two arms paired by
    seed)."""
    if [r["seed"] for r in reference] != [r["seed"] for r in rows]:
        raise ValueError("the arms must have the same seeds in the same order")
    a = np.array([share(r) for r in reference])
    b = np.array([share(r) for r in rows])
    if a.mean() == 0:
        return {"gain": None, "low": 0.0, "high": 0.0}
    draws = rng.integers(len(a), size=(resamples, len(a)))
    means_a, means_b = a[draws].mean(axis=1), b[draws].mean(axis=1)
    # A resample in which the reference's share is 0 counts as no gain.
    ratios = np.where(means_a > 0, means_b / np.where(means_a > 0, means_a, 1.0) - 1.0, 0.0)
    low, high = np.percentile(ratios, [2.5, 97.5])
    return {"gain": float(b.mean() / a.mean() - 1.0), "low": float(low), "high": float(high)}


def verdict(report, rule):
    """H1: gain of at least MIN_GAIN with the interval above 0. H2: no more
    than MAX_COEXISTENCE_LOSS of the episodes fewer with both species to
    the end than the reference."""
    arm, reference = report[rule], report["never"]
    h1 = arm["share"]["gain"] is not None and arm["share"]["gain"] >= MIN_GAIN and arm["share"]["low"] > 0
    h2 = reference["coexist"] - arm["coexist"] <= MAX_COEXISTENCE_LOSS * reference["episodes"]
    return {"H1_share": bool(h1), "H2_coexistence": bool(h2), "passed": bool(h1 and h2)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True, help="results/give_<name>.json")
    parser.add_argument("--rules", nargs="+", default=list(RULES[1:]), choices=RULES[1:])
    parser.add_argument("--checkpoint", default=str(BE01))
    parser.add_argument("--episodes", type=int, default=400)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    rules = ["never"] + args.rules
    jobs = [(args.checkpoint, rule, args.seed + i) for rule in rules for i in range(args.episodes)]
    with ProcessPoolExecutor(args.workers) as pool:
        rows = list(pool.map(play, jobs, chunksize=1))
    arms = {rule: rows[i * args.episodes : (i + 1) * args.episodes] for i, rule in enumerate(rules)}
    report = {rule: summary(arms[rule]) for rule in rules}
    for rule in rules[1:]:
        # A fresh generator per rule: the same resamples whatever the order.
        report[rule]["share"] = gain(arms["never"], arms[rule], np.random.default_rng(0))
        report[rule]["verdict"] = verdict(report, rule)
    report["settings"] = {"checkpoint": args.checkpoint, "world": WORLD, "first_seed": args.seed, "episodes": args.episodes}
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / f"give_{args.name}.json").write_text(json.dumps({"report": report, "episodes": arms}, indent=1) + "\n")
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
