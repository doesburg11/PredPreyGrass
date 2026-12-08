"""Play episodes of the family world and summarize them per episode:
how long both species last, predator births per family, how close
predators stay to their family, and the reward that reached family
members.

Plays a trained checkpoint with the settings of its own run, or, with
--random, uniformly random actions in a named world of
config/config_env.py (a check of the script, not a result).

Run from the repository root:

    python -m predpreygrass.non_evolutionary.continuous_space.family_reward_continuous.measure_families \\
        --checkpoint <run>/checkpoint --episodes 200 --seed 4000 --workers 12 --out <file.json>
"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np

SAMPLE_EVERY = 100  # physics steps between samples of where predators are
NEAR = 100.0  # arena units: "near" a family member


def sample_positions(env):
    """Per living predator with another predator alive: (has a living
    family member, distance to the nearest family member or None,
    whether the nearest predator of all is family)."""
    samples = []
    for animal in env.predators:
        others = [
            (env.torus.distance(animal.position, other.position), other.family == animal.family)
            for other in env.predators
            if other is not animal
        ]
        if not others:
            continue
        kin = [distance for distance, same in others if same]
        samples.append((bool(kin), min(kin) if kin else None, min(others)[1]))
    return samples


def play(job):
    """One episode; returns its record."""
    checkpoint, settings, seed = job
    from predpreygrass.non_evolutionary.continuous_space.family_reward_continuous.environment import PredPreyGrassContinuous

    if checkpoint is None:
        env = PredPreyGrassContinuous(settings)
        rng = np.random.default_rng(seed)
        size = env.action_spaces["predator_0"].n

        def act(obs):
            return {agent: int(rng.integers(size)) for agent in sorted(env.active)}

    else:
        import torch

        from predpreygrass.non_evolutionary.continuous_space.family_reward_continuous.checkpoints import (
            checkpoint_env_config,
            load_modules,
        )
        from predpreygrass.non_evolutionary.continuous_space.family_reward_continuous.eval import select_actions

        torch.set_num_threads(1)
        env = PredPreyGrassContinuous(dict(checkpoint_env_config(checkpoint), **settings))
        modules = load_modules(checkpoint)
        generator = torch.Generator().manual_seed(seed)

        def act(obs):
            return select_actions(modules, {agent: obs[agent] for agent in env.active}, generator, True)

    obs, _ = env.reset(seed=seed)
    families = env.families["predator"]
    family_of = {a.id: a.family for a in env.predators}
    births = [0] * max(families, 1)
    family_reward = 0.0
    predator_steps = 0
    with_kin = near_kin = nearest_is_kin = samples = 0
    next_sample = 0
    while True:
        before = env.time_step
        obs, _, terms, truncs, infos = env.step(act(obs))
        predator_steps += len(env.predators) * (env.time_step - before)
        for agent, info in infos.items():
            if not agent.startswith("predator"):
                continue
            if info.get("born"):
                family_of[agent] = info.get("family")
                births[info.get("family") or 0] += 1
            family_reward += info.get("family_reward", 0.0)
        if env.time_step >= next_sample:
            next_sample = env.time_step + SAMPLE_EVERY
            for has_kin, distance, kin_nearest in sample_positions(env):
                samples += 1
                with_kin += has_kin
                near_kin += has_kin and distance <= NEAR
                nearest_is_kin += kin_nearest
        if terms["__all__"] or truncs["__all__"]:
            break
    alive = [0] * max(families, 1)
    for animal in env.predators:
        alive[animal.family or 0] += 1
    return {
        "seed": seed,
        "physics_steps": env.time_step,
        "outcome": "coexist" if env.predators and env.prey else ("prey_extinct" if env.predators else "predators_extinct"),
        "predator_births": sum(births),
        "predator_births_per_family": births,
        "predators_alive_per_family": alive,
        "prey_births": env.births["prey"],
        "predator_steps": predator_steps,
        "family_reward": family_reward,
        "samples": samples,
        "samples_with_kin": with_kin,
        "samples_near_kin": near_kin,
        "samples_nearest_is_kin": nearest_is_kin,
    }


def summarize(episodes):
    def total(key):
        return sum(e[key] for e in episodes)

    outcomes = {}
    for e in episodes:
        outcomes[e["outcome"]] = outcomes.get(e["outcome"], 0) + 1
    with_kin = total("samples_with_kin")
    return {
        "outcomes": outcomes,
        "mean_physics_steps": float(np.mean([e["physics_steps"] for e in episodes])),
        "predator_births_per_episode": total("predator_births") / len(episodes),
        "prey_births_per_episode": total("prey_births") / len(episodes),
        "mean_predators": total("predator_steps") / total("physics_steps"),
        "family_reward_per_episode": total("family_reward") / len(episodes),
        # Of the samples of predators with a living family member: the
        # share with one within NEAR units.
        "near_kin_share": total("samples_near_kin") / with_kin if with_kin else None,
        "nearest_is_kin_share": total("samples_nearest_is_kin") / total("samples") if total("samples") else None,
        "samples_with_kin": with_kin,
    }


def main():
    from predpreygrass.non_evolutionary.continuous_space.family_reward_continuous.config import config_env

    parser = argparse.ArgumentParser()
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--checkpoint")
    source.add_argument("--random", metavar="WORLD", help="random actions in this world of config/config_env.py")
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="one more setting (JSON value)")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    settings = dict(getattr(config_env, args.random)) if args.random else {}
    for item in args.set:
        key, value = item.split("=", 1)
        settings[key] = json.loads(value)
    jobs = [(args.checkpoint, settings, args.seed + i) for i in range(args.episodes)]
    with ProcessPoolExecutor(args.workers) as pool:
        episodes = list(pool.map(play, jobs))
    result = {
        "checkpoint": args.checkpoint,
        "random_world": args.random,
        "settings": settings,
        "episodes": args.episodes,
        "first_seed": args.seed,
        "summary": summarize(episodes),
        "per_episode": episodes,
    }
    with open(args.out, "w") as f:
        json.dump(result, f, indent=1)
    print(json.dumps(result["summary"], indent=1))


if __name__ == "__main__":
    main()
