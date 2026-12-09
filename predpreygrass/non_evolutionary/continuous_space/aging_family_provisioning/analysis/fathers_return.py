"""Do loaded fathers head for the mother? (RESULTS.md, section 14.3)

Plays a checkpoint of the fathers training with its own settings and, at
every decision, looks at each male that has a mate target (the living
carrier of his youngest dependent child) more than the hand-over range
away. Over the decision it measures how fast he moved toward where she was
(his displacement along the direction to her, per physics step, as a share
of the predators' top speed: 1 is straight at her at full speed) and how
fast she moved toward where he was. Decisions are split by whether he
carried a load at their start and by the distance at their start.

    python -m predpreygrass.non_evolutionary.continuous_space.aging_family_provisioning.analysis.fathers_return \
        play <checkpoint> <out.json> [--episodes 50] [--seed 14000] [--workers 4]
    python -m ...analysis.fathers_return report <treatment.json> <control.json> <out.json>
"""

import argparse
import json
import math
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

SEEDS = list(range(14000, 14050))
BANDS = (("100_to_200", 100.0, 200.0), ("200_to_400", 200.0, 400.0), ("over_400", 400.0, math.inf))
GROUPS = ("loaded", "unloaded")
RESAMPLES = 10_000


def band_of(distance):
    for name, low, high in BANDS:
        if low < distance <= high:
            return name
    return None


def toward(offset_to_other, displacement, steps, top_speed):
    """Speed along the direction to the other, as a share of top speed."""
    dx, dy = offset_to_other
    length = math.hypot(dx, dy)
    return (displacement[0] * dx + displacement[1] * dy) / length / steps / top_speed


def play(job):
    """One episode: per (band, group) the number of decisions and the sums
    of the father's and the mother's speed toward the other."""
    checkpoint, seed = job
    import torch

    from predpreygrass.non_evolutionary.continuous_space.aging_family_provisioning.checkpoints import checkpoint_env_config, load_modules
    from predpreygrass.non_evolutionary.continuous_space.aging_family_provisioning.environment import PredPreyGrassContinuous
    from predpreygrass.non_evolutionary.continuous_space.aging_family_provisioning.eval import select_actions

    torch.set_num_threads(1)
    env = PredPreyGrassContinuous(checkpoint_env_config(checkpoint))
    modules = load_modules(checkpoint)
    generator = torch.Generator().manual_seed(seed)
    obs, _ = env.reset(seed=seed)
    top = env.top_speed["predator"]
    cells = {f"{band}|{group}": [0, 0.0, 0.0] for band, _, _ in BANDS for group in GROUPS}
    male_decisions = loaded_decisions = near_decisions = 0
    while True:
        before = []
        active = set(env.active)
        for male in env.predators:
            if male.sex != "male" or not male.alive or male.id not in active:
                continue
            mother = env._youngest_child_carrier(male)
            if mother is None:
                continue
            male_decisions += 1
            loaded_decisions += male.load > 0
            offset = env.torus.offset(male.position, mother.position)
            band = band_of(math.hypot(*offset))
            near_decisions += band is None  # within the hand-over range
            if band is not None:
                group = "loaded" if male.load > 0 else "unloaded"
                before.append((male, mother, (male.position.x, male.position.y), (mother.position.x, mother.position.y), offset, f"{band}|{group}"))
        start = env.time_step
        actions = select_actions(modules, {agent: obs[agent] for agent in env.active}, generator, True)
        obs, _, terms, truncs, _ = env.step(actions)
        steps = env.time_step - start
        alive = {id(animal) for animal in env.predators if animal.alive}
        for male, mother, male_was, mother_was, offset, cell in before:
            if steps <= 0 or id(male) not in alive or id(mother) not in alive:
                continue
            male_moved = env.torus.offset(type(male.position)(*male_was), male.position)
            mother_moved = env.torus.offset(type(mother.position)(*mother_was), mother.position)
            cells[cell][0] += 1
            cells[cell][1] += toward(offset, male_moved, steps, top)
            cells[cell][2] += toward((-offset[0], -offset[1]), mother_moved, steps, top)
        if terms["__all__"] or truncs["__all__"]:
            break
    return {
        "seed": seed,
        "cells": cells,
        "male_decisions_with_target": male_decisions,
        "loaded_decisions": int(loaded_decisions),
        "decisions_within_range": int(near_decisions),
    }


def pooled(rows):
    """Per band and group: decisions, the father's and the mother's mean
    speed toward the other. Then the loaded fathers' mean speed toward her
    over all their decisions, and loaded minus unloaded with the bands
    weighted by the loaded decisions in them (bands without one of the two
    groups cannot be compared and are left out of the difference; the
    loaded decisions left out are counted)."""
    out = {}
    for band, _, _ in BANDS:
        for group in GROUPS:
            n = sum(row["cells"][f"{band}|{group}"][0] for row in rows)
            out[f"{band}|{group}"] = {
                "decisions": n,
                "father_toward": sum(row["cells"][f"{band}|{group}"][1] for row in rows) / n if n else None,
                "mother_toward": sum(row["cells"][f"{band}|{group}"][2] for row in rows) / n if n else None,
            }
    weight = total = count = loaded = 0.0
    for band, _, _ in BANDS:
        a, b = out[f"{band}|loaded"], out[f"{band}|unloaded"]
        if a["decisions"]:
            count += a["decisions"]
            loaded += a["decisions"] * a["father_toward"]
        if a["decisions"] and b["decisions"]:
            weight += a["decisions"]
            total += a["decisions"] * (a["father_toward"] - b["father_toward"])
    return out, (total / weight if weight else None), (loaded / count if count else None), int(count - weight)


def interval(values):
    """The 95% percentile interval of the defined values and the number of
    undefined ones; (None, n) when none is defined."""
    defined = [value for value in values if value is not None]
    if not defined:
        return None, len(values)
    return [float(v) for v in np.percentile(defined, [2.5, 97.5])], len(values) - len(defined)


def describe(rows, rng):
    cells, difference, loaded, left_out = pooled(rows)
    draws = rng.integers(len(rows), size=(RESAMPLES, len(rows)))
    samples = [pooled([rows[i] for i in draw]) for draw in draws]
    loaded_ci, loaded_undefined = interval([s[2] for s in samples])
    difference_ci, difference_undefined = interval([s[1] for s in samples])
    return {
        "episodes": len(rows),
        "share_of_decisions_loaded": sum(r["loaded_decisions"] for r in rows) / max(1, sum(r["male_decisions_with_target"] for r in rows)),
        "cells": cells,
        "father_toward_loaded": loaded,
        "father_toward_loaded_ci95": loaded_ci,
        "loaded_minus_unloaded": difference,
        "loaded_minus_unloaded_ci95": difference_ci,
        "loaded_decisions_left_out_of_the_difference": left_out,
        "resamples_undefined": {"loaded": loaded_undefined, "difference": difference_undefined},
    }


def report(treatment, control):
    rng = np.random.default_rng(0)
    out = {}
    for arm, rows in (("treatment", treatment), ("control", control)):
        if [row["seed"] for row in rows] != SEEDS:
            raise ValueError(f"{arm}: not the registered seeds")
        out[arm] = describe(rows, rng)
    t = out["treatment"]
    above = lambda ci: ci is not None and ci[0] > 0  # noqa: E731
    out["loaded_fathers_approach_her"] = bool(above(t["father_toward_loaded_ci95"]))
    out["more_than_unloaded_fathers"] = bool(above(t["loaded_minus_unloaded_ci95"]))
    out["loaded_fathers_head_for_the_mother"] = out["loaded_fathers_approach_her"] and out["more_than_unloaded_fathers"]
    return out


def main():
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("play")
    p.add_argument("checkpoint")
    p.add_argument("out")
    p.add_argument("--episodes", type=int, default=len(SEEDS))
    p.add_argument("--seed", type=int, default=SEEDS[0])
    p.add_argument("--workers", type=int, default=4)
    r = commands.add_parser("report")
    r.add_argument("treatment")
    r.add_argument("control")
    r.add_argument("out")
    args = parser.parse_args()
    if args.command == "play":
        jobs = [(args.checkpoint, args.seed + i) for i in range(args.episodes)]
        with ProcessPoolExecutor(args.workers) as pool:
            rows = list(pool.map(play, jobs))
        Path(args.out).write_text(json.dumps({"checkpoint": args.checkpoint, "per_episode": rows}, indent=1))
    else:
        load = lambda path: json.loads(Path(path).read_text())["per_episode"]  # noqa: E731
        result = report(load(args.treatment), load(args.control))
        Path(args.out).write_text(json.dumps(result, indent=1))
        json.dump(result, sys.stdout, indent=1)


if __name__ == "__main__":
    main()
