"""The give screen (RESULTS.md, section 1): can giving by a fixed rule
raise predator births at all, with frozen policies?

Plays run BE-01 of base_environment_continuous (33 inputs, 48 actions) in
the family world without kin inputs. The policy chooses every move; this
script adds the give part of a predator's action by a fixed rule, decided
anew at every decision from the state at that moment:

- never: the reference;
- always: every predator gives;
- hungrier: a predator gives if its receiver has less energy than itself;
- rescue: a predator gives if its receiver has less than RESCUE_BELOW.

The receiver is the environment's (receiver_of). The same seeds in every
arm; the arms play the same episode until the first gift.

    python -m predpreygrass.non_evolutionary.continuous_space.family_reward_continuous.analysis.give_screen \\
        --name screen --seed 5000 --episodes 200 --workers 4
"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
BE01 = (
    HERE.parents[1] / "base_environment_continuous" / "runs" / "base_environment_continuous_2026-10-13_11-25-07_420466" / "checkpoint"
)
WORLD = {"predator_count": 9, "family_predator_count": 3, "give_predator": True}
RULES = ("never", "always", "hungrier", "rescue")
RESCUE_BELOW = 2.5  # half a newborn's energy
MIN_GAIN = 0.10  # H1: at least 10% more predator births
MAX_COEXISTENCE_LOSS = 0.10  # H2: of the episodes
RESAMPLES = 10_000


def gives(env, predator, rule):
    """Whether the rule sets the give part of this predator's action."""
    if rule == "never":
        return False
    if rule == "always":
        return True
    receiver = env.receiver_of(predator)
    if receiver is None:
        return False
    if rule == "hungrier":
        return receiver.energy < predator.energy
    if rule == "rescue":
        return receiver.energy < RESCUE_BELOW
    raise ValueError(f"unknown rule {rule!r}")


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
    from predpreygrass.non_evolutionary.continuous_space.family_reward_continuous.measure_families import Recorder

    torch.set_num_threads(1)
    env = PredPreyGrassContinuous(dict(checkpoint_env_config(checkpoint), **WORLD))
    modules = load_modules(checkpoint)
    generator = torch.Generator().manual_seed(seed)
    obs, _ = env.reset(seed=seed)
    recorder = Recorder(env)
    starved = 0
    while True:
        actions = select_actions(modules, {agent: obs[agent] for agent in env.active}, generator, True)
        for predator in env.predators:
            if predator.id in actions and gives(env, predator, rule):
                actions[predator.id] += MOVES
        obs, _, terms, truncs, infos = env.step(actions)
        starved += sum(1 for agent, info in infos.items() if agent.startswith("predator") and info.get("starved"))
        if terms["__all__"] or truncs["__all__"]:
            break
    return {
        "seed": seed,
        "physics_steps": env.time_step,
        "coexist": bool(env.predators and env.prey),
        "predators_extinct": not env.predators,
        "predator_births": env.births["predator"],
        "prey_births": env.births["prey"],
        "predators_starved": starved,
        "predator_steps": recorder.predator_steps,
        "energy_given": env.energy_given,
    }


def summary(rows):
    return {
        "episodes": len(rows),
        "coexist": sum(r["coexist"] for r in rows),
        "predators_extinct": sum(r["predators_extinct"] for r in rows),
        "mean_physics_steps": float(np.mean([r["physics_steps"] for r in rows])),
        "predator_births_per_episode": float(np.mean([r["predator_births"] for r in rows])),
        "prey_births_per_episode": float(np.mean([r["prey_births"] for r in rows])),
        "predators_starved_per_episode": float(np.mean([r["predators_starved"] for r in rows])),
        "mean_predators": sum(r["predator_steps"] for r in rows) / sum(r["physics_steps"] for r in rows),
        "energy_given_per_episode": float(np.mean([r["energy_given"] for r in rows])),
    }


def gain(reference, rows, rng, resamples=RESAMPLES):
    """Relative gain in predator births per episode over the reference,
    with a 95% bootstrap interval (episodes resampled within each arm)."""
    a = np.array([r["predator_births"] for r in reference], dtype=float)
    b = np.array([r["predator_births"] for r in rows], dtype=float)
    means_a = a[rng.integers(len(a), size=(resamples, len(a)))].mean(axis=1)
    means_b = b[rng.integers(len(b), size=(resamples, len(b)))].mean(axis=1)
    # A resample without births in the reference counts as no gain.
    ratios = np.where(means_a > 0, means_b / np.where(means_a > 0, means_a, 1.0) - 1.0, 0.0)
    low, high = np.percentile(ratios, [2.5, 97.5])
    value = b.mean() / a.mean() - 1.0 if a.mean() > 0 else None
    return {"gain": value, "low": float(low), "high": float(high)}


def verdict(report, rule):
    """H1: gain of at least MIN_GAIN with the interval above 0. H2: no more
    than MAX_COEXISTENCE_LOSS of the episodes fewer with both species to
    the end than the reference."""
    arm, reference = report[rule], report["never"]
    h1 = arm["births"]["gain"] is not None and arm["births"]["gain"] >= MIN_GAIN and arm["births"]["low"] > 0
    h2 = reference["coexist"] - arm["coexist"] <= MAX_COEXISTENCE_LOSS * reference["episodes"]
    return {"H1_births": bool(h1), "H2_coexistence": bool(h2), "passed": bool(h1 and h2)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True, help="results/give_<name>.json")
    parser.add_argument("--rules", nargs="+", default=list(RULES[1:]), choices=RULES[1:])
    parser.add_argument("--checkpoint", default=str(BE01))
    parser.add_argument("--episodes", type=int, default=200)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    rules = ["never"] + args.rules
    jobs = [(args.checkpoint, rule, args.seed + i) for rule in rules for i in range(args.episodes)]
    with ProcessPoolExecutor(args.workers) as pool:
        rows = list(pool.map(play, jobs, chunksize=1))
    arms = {rule: rows[i * args.episodes : (i + 1) * args.episodes] for i, rule in enumerate(rules)}
    report = {rule: summary(arms[rule]) for rule in rules}
    for rule in rules[1:]:
        # A fresh generator per rule: the same resamples whatever the order.
        report[rule]["births"] = gain(arms["never"], arms[rule], np.random.default_rng(0))
        report[rule]["verdict"] = verdict(report, rule)
    report["settings"] = {"checkpoint": args.checkpoint, "world": WORLD, "first_seed": args.seed, "episodes": args.episodes}
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / f"give_{args.name}.json").write_text(json.dumps({"report": report, "episodes": arms}, indent=1) + "\n")
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
