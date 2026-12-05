"""Life tables from frozen policies: who dies when and of what, who gives
birth at what age, and how much predators of each life stage eat.

Plays a trained checkpoint (by default run BE-01 of
base_environment_continuous, which has no age in its observations, so it
plays here unchanged) for a number of episodes, with the checkpoint's
environment settings plus a named set of aging settings from
config/config_env.py, and writes a JSON summary. Ages are in physics steps
(8 per decision).

Run from the repository root:

    python -m predpreygrass.non_evolutionary.continuous_space.aging_continuous.measure_lifespans \
        --settings base --episodes 100 --workers 12 --out <file.json>
"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
BASE_RUNS = HERE.parent / "base_environment_continuous" / "runs"
BE01 = BASE_RUNS / "base_environment_continuous_2026-10-13_11-25-07_420466" / "checkpoint"
QUANTILES = (10, 25, 50, 75, 90)
# Predator age bands, the same whatever the settings: AGING's life stages.
BANDS = (("under_1500", 0, 1500), ("1500_to_3500", 1500, 3500), ("3500_to_5000", 3500, 5000), ("5000_and_over", 5000, None))


def band_of(age):
    """The band of a recorded age: an age on a boundary belongs to the
    older band, as in the environment's rules."""
    for name, low, high in BANDS:
        if high is None or age < high:
            return name

def play(job):
    """One episode; returns its records."""
    checkpoint, overrides, seed = job
    import torch

    from predpreygrass.non_evolutionary.continuous_space.aging_continuous.checkpoints import checkpoint_env_config, load_modules
    from predpreygrass.non_evolutionary.continuous_space.aging_continuous.environment import (
        AGE_BAND,
        SPECIES,
        STAGES,
        PredPreyGrassContinuous,
    )
    from predpreygrass.non_evolutionary.continuous_space.aging_continuous.eval import select_actions

    torch.set_num_threads(1)
    config = checkpoint_env_config(checkpoint)
    config.update(overrides)
    env = PredPreyGrassContinuous(config)
    modules = load_modules(checkpoint)
    generator = torch.Generator().manual_seed(seed)
    obs, _ = env.reset(seed=seed)
    initial = {a.id: a.age for a in env.predators + env.prey}
    decisions = 0
    while True:
        actions = select_actions(modules, {agent: obs[agent] for agent in env.active}, generator, True)
        obs, _, terms, truncs, _ = env.step(actions)
        decisions += 1
        if terms["__all__"] or truncs["__all__"]:
            break
    # Energy eaten per predator life stage; the environment counts the
    # physics steps lived per stage (env.exposure).
    stage_energy = dict.fromkeys(STAGES, 0.0)
    stage_meals = dict.fromkeys(STAGES, 0)
    for _, _, stage, gained, _ in env.meal_log:
        stage_energy[stage] += gained
        stage_meals[stage] += 1
    band_steps = dict.fromkeys((name for name, _, _ in BANDS), 0)
    for index, steps in env.age_exposure["predator"].items():
        band_steps[band_of(index * AGE_BAND)] += steps
    band_energy = dict.fromkeys(band_steps, 0.0)
    for _, age, _, gained, _ in env.meal_log:
        band_energy[band_of(age)] += gained
    births = {species: sum(1 for b in env.birth_log if b[1] == species) for species in SPECIES}
    return {
        "seed": seed,
        "band_steps": band_steps,
        "band_energy": band_energy,
        "births_count": births,
        "catches": sum(1 for d in env.death_log if d[3] == "caught"),
        "energy_eaten": sum(m[3] for m in env.meal_log),
        "transfers": len(env.transfer_log),
        "transfers_without_recipient": sum(1 for t in env.transfer_log if t[1] is None),
        "energy_offered": sum(t[2] for t in env.transfer_log),
        "energy_received": sum(t[3] for t in env.transfer_log),
        "physics_steps": env.time_step,
        "decisions": decisions,
        "outcome": "coexist" if env.predators and env.prey else ("prey_extinct" if env.predators else "predators_extinct"),
        "initial": initial,
        "deaths": env.death_log,
        "births": env.birth_log,
        "alive": [(a.id, a.species, a.age) for a in env.predators + env.prey],
        "population_steps": {species: sum(env.exposure[species].values()) for species in SPECIES},
        "stage_steps": dict(env.exposure["predator"]),
        "stage_energy": stage_energy,
        "stage_meals": stage_meals,
    }


def quantiles(values):
    if not len(values):
        return None
    return {f"q{q}": float(np.percentile(values, q)) for q in QUANTILES} | {"mean": float(np.mean(values)), "n": len(values)}


def kaplan_meier(durations, died):
    """Survival by age with right-censoring (animals alive at the end of an
    episode). Returns the ages at which survival first falls to 75, 50, 25
    and 10 percent (None if it never does)."""
    durations = np.asarray(durations, dtype=float)
    died = np.asarray(died, dtype=bool)
    order = np.argsort(durations, kind="stable")
    durations, died = durations[order], died[order]
    at_risk = len(durations)
    survival = 1.0
    marks = {75: None, 50: None, 25: None, 10: None}
    i = 0
    while i < len(durations):
        j = i
        deaths = 0
        while j < len(durations) and durations[j] == durations[i]:
            deaths += died[j]
            j += 1
        if deaths:
            survival *= 1.0 - deaths / at_risk
            for mark in marks:
                if marks[mark] is None and survival <= mark / 100 + 1e-12:
                    marks[mark] = float(durations[i])
        at_risk -= j - i
        i = j
    return {f"survival_{mark}pct_age": age for mark, age in marks.items()}


def summarize(episodes, species):
    """Lifespans count from birth; animals present at the start of an
    episode with a drawn initial age are left out of the survival curve and
    of the births per life (their earlier life was not observed) but kept
    in the cause counts."""
    deaths = [d for e in episodes for d in e["deaths"] if d[1] == species]
    by_cause = {}
    for cause in ("caught", "starved", "died_of_age"):
        ages = [d[2] for d in deaths if d[3] == cause]
        by_cause[cause] = {"share": len(ages) / len(deaths) if deaths else None, "age": quantiles(ages)}
    durations, died = [], []
    lifetime_births = []
    for e in episodes:
        founders = {agent for agent, age in e["initial"].items() if age > 0}
        births = {}
        for parent, sp, _, _ in e["births"]:
            if sp == species:
                births[parent] = births.get(parent, 0) + 1
        for agent, sp, age, _, _ in e["deaths"]:
            if sp == species and agent not in founders:
                lifetime_births.append(births.get(agent, 0))
                durations.append(age)
                died.append(True)
        for agent, sp, age in e["alive"]:
            if sp == species and agent not in founders:
                durations.append(age)
                died.append(False)
    birth_ages = [b[2] for e in episodes for b in e["births"] if b[1] == species]
    steps = sum(e["physics_steps"] for e in episodes)
    return {
        "mean_population": sum(e["population_steps"][species] for e in episodes) / steps,
        "deaths": len(deaths),
        "alive_at_end": sum(1 for e in episodes for a in e["alive"] if a[1] == species),
        "death_causes": by_cause,
        "age_at_death": quantiles([d[2] for d in deaths]),
        "survival": kaplan_meier(durations, died),
        "parent_age_at_birth": quantiles(birth_ages),
        "births_per_life_of_the_dead": quantiles(lifetime_births),
        "childless_share_of_the_dead": float(np.mean(np.asarray(lifetime_births) == 0)) if lifetime_births else None,
    }


def main():
    from predpreygrass.non_evolutionary.continuous_space.aging_continuous.config import config_env
    from predpreygrass.non_evolutionary.continuous_space.aging_continuous.environment import STAGES

    parser = argparse.ArgumentParser()
    parser.add_argument("--settings", default="base", help="name of a settings dict in config/config_env.py (base: none)")
    parser.add_argument("--checkpoint", default=str(BE01))
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    overrides = {} if args.settings == "base" else dict(getattr(config_env, args.settings))
    jobs = [(args.checkpoint, overrides, args.seed + i) for i in range(args.episodes)]
    with ProcessPoolExecutor(args.workers) as pool:
        episodes = list(pool.map(play, jobs))
    outcomes = {}
    for e in episodes:
        outcomes[e["outcome"]] = outcomes.get(e["outcome"], 0) + 1
    stage_steps = {s: sum(e["stage_steps"][s] for e in episodes) for s in STAGES}
    stage_energy = {s: sum(e["stage_energy"][s] for e in episodes) for s in STAGES}
    total_steps = sum(stage_steps.values())
    total_energy = sum(stage_energy.values())
    summary = {
        "settings": args.settings,
        "overrides": overrides,
        "checkpoint": args.checkpoint,
        "episodes": args.episodes,
        "first_seed": args.seed,
        "outcomes": outcomes,
        "mean_physics_steps": float(np.mean([e["physics_steps"] for e in episodes])),
        "predator": summarize(episodes, "predator"),
        "prey": summarize(episodes, "prey"),
        "predator_stages": {
            s: {
                "share_of_predator_time": stage_steps[s] / total_steps if total_steps else None,
                "share_of_energy_eaten": stage_energy[s] / total_energy if total_energy else None,
                "energy_eaten_per_1000_steps": 1000 * stage_energy[s] / stage_steps[s] if stage_steps[s] else None,
                "catches_per_1000_steps": 1000 * sum(e["stage_meals"][s] for e in episodes) / stage_steps[s]
                if stage_steps[s]
                else None,
            }
            for s in STAGES
        },
    }
    band_steps = {name: sum(e["band_steps"][name] for e in episodes) for name, _, _ in BANDS}
    band_energy = {name: sum(e["band_energy"][name] for e in episodes) for name, _, _ in BANDS}
    summary["predator_age_bands"] = {
        name: {
            "share_of_predator_time": band_steps[name] / sum(band_steps.values()),
            "share_of_energy_eaten": band_energy[name] / sum(band_energy.values()) if sum(band_energy.values()) else None,
            "energy_eaten_per_1000_steps": 1000 * band_energy[name] / band_steps[name] if band_steps[name] else None,
        }
        for name, _, _ in BANDS
    }
    # One row per episode, for comparisons between settings.
    summary["per_episode"] = [
        {
            "seed": e["seed"],
            "outcome": e["outcome"],
            "physics_steps": e["physics_steps"],
            "predator_steps": e["population_steps"]["predator"],
            "prey_steps": e["population_steps"]["prey"],
            "predator_births": e["births_count"]["predator"],
            "prey_births": e["births_count"]["prey"],
            "catches": e["catches"],
            "energy_eaten": e["energy_eaten"],
            "transfers": e["transfers"],
            "transfers_without_recipient": e["transfers_without_recipient"],
            "energy_offered": e["energy_offered"],
            "energy_received": e["energy_received"],
            "post_fertile_steps": e["stage_steps"]["post_fertile"],
        }
        for e in episodes
    ]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({key: value for key, value in summary.items() if key != "per_episode"}, indent=2))


if __name__ == "__main__":
    main()
