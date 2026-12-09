"""The hand-over reward (RESULTS.md, section 16): the early check and the end
tests of one pair of runs, a run with the reward (TRAIN_FATHERS_REWARD) and
a reference run without it (TRAIN_FATHERS) trained beside it.

Per arm two files: a summary of measure_lifespans.py (--settings base) and
the per-episode rows of analysis/fathers_return.py play.

    python -m predpreygrass.non_evolutionary.continuous_space.aging_family_provisioning.analysis.fathers_reward_check \
        early|final <pair number> <reward summary> <reference summary> <reward return rows> <reference return rows>
"""

import json
import sys
from pathlib import Path

import numpy as np

from predpreygrass.non_evolutionary.continuous_space.aging_family_provisioning.analysis import fathers_return

RESULTS = Path(__file__).resolve().parent / "results"
ITERATIONS = 1000  # per run
ITERATION = {"early": "iter_000300", "final": "checkpoint"}  # the checkpoint folder's name
SEEDS = {"early": list(range(15000, 15100)), "final": list(range(16000, 16200))}  # measure_lifespans
RETURN_SEEDS = {"early": list(range(15100, 15150)), "final": list(range(16200, 16300))}  # fathers_return
KILL_APPROACH_BELOW = 0.12  # the loaded fathers' speed toward the mother, share of top speed
FOOD_RATIO = 1.25  # T1: energy received, reward arm over reference
VIABLE = 0.75  # D0: share of episodes in which both species last
RESAMPLES = 10_000
ARMS = ("reward", "reference")


def check_run(path, checkpoint, arm, stage):
    """The checkpoint must be the stage's, of a run trained with the arm's
    settings and the registered PPO settings."""
    from predpreygrass.non_evolutionary.continuous_space.aging_family_provisioning.checkpoints import run_settings
    from predpreygrass.non_evolutionary.continuous_space.aging_family_provisioning.config import config_env
    from predpreygrass.non_evolutionary.continuous_space.aging_family_provisioning.config.config_ppo import config_ppo

    arms = {"reward": config_env.TRAIN_FATHERS_REWARD, "reference": config_env.TRAIN_FATHERS}
    expected = dict(config_env.config_env, **arms[arm])
    trained = run_settings(checkpoint)
    if trained is None or trained["config_env"] != json.loads(json.dumps(expected)):
        raise ValueError(f"{path}: the run was not trained with the {arm} settings")
    registered = dict(config_ppo, iterations=ITERATIONS, num_env_runners=14, init_checkpoint=None, frozen_policies=[])
    for key, value in registered.items():
        if not key.endswith("_dir") and trained["config_ppo"].get(key) != value:
            raise ValueError(f"{path}: the run's PPO setting {key} is not the registered one")
    if Path(checkpoint).name != ITERATION[stage]:
        raise ValueError(f"{path}: not the {stage} checkpoint")


def load(summary_path, return_path, arm, stage):
    summary = json.loads(Path(summary_path).read_text())
    returned = json.loads(Path(return_path).read_text())
    check_run(summary_path, summary["checkpoint"], arm, stage)
    check_run(return_path, returned["checkpoint"], arm, stage)
    if Path(summary["checkpoint"]).resolve() != Path(returned["checkpoint"]).resolve():
        raise ValueError(f"{arm}: the two files are not of the same checkpoint")
    if summary["settings"] != "base" or summary["overrides"]:
        raise ValueError(f"{summary_path}: must be played with the run's own settings")
    if [row["seed"] for row in summary["per_episode"]] != SEEDS[stage]:
        raise ValueError(f"{summary_path}: not the registered seeds")
    if [row["seed"] for row in returned["per_episode"]] != RETURN_SEEDS[stage]:
        raise ValueError(f"{return_path}: not the registered seeds")
    return summary["per_episode"], returned["per_episode"]


def children(row):
    return row["children"]["all"]["independent"]


def describe(rows):
    n = len(rows)
    steps = sum(row["physics_steps"] for row in rows)
    return {
        "episodes": n,
        "coexist": sum(row["outcome"] == "coexist" for row in rows),
        "energy_received_per_episode": sum(row["energy_received"] for row in rows) / n,
        "energy_handed_over_per_episode": sum(row["energy_handed_over"] for row in rows) / n,
        "energy_eaten_per_episode": sum(row["energy_eaten"] for row in rows) / n,
        "children_independent_per_episode": sum(children(row) for row in rows) / n,
        "predator_births_per_episode": sum(row["predator_births"] for row in rows) / n,
        "mean_predators": sum(row["predator_steps"] for row in rows) / steps,
        "mean_prey": sum(row["prey_steps"] for row in rows) / steps,
    }


def difference(reward, reference, value, rng):
    """Reward arm minus reference in the mean per episode of value(row),
    with a 95% bootstrap interval (percentile; episodes paired by seed)."""
    a = np.array([value(row) for row in reward], dtype=float)
    b = np.array([value(row) for row in reference], dtype=float)
    draws = rng.integers(len(a), size=(RESAMPLES, len(a)))
    low, high = np.percentile(a[draws].mean(axis=1) - b[draws].mean(axis=1), [2.5, 97.5])
    return {"difference": float(a.mean() - b.mean()), "ci95": [float(low), float(high)], "above_zero": bool(low > 0)}


def approach(rows):
    """The loaded fathers' mean speed toward the mother over all their
    decisions beyond the hand-over range (None without such decisions)."""
    return fathers_return.pooled(rows)[2]


def movement(rows):
    cells, versus_unloaded, loaded, _ = fathers_return.pooled(rows)
    with_target = sum(row["male_decisions_with_target"] for row in rows)
    return {
        "episodes": len(rows),
        "father_toward_loaded": loaded,
        "loaded_minus_unloaded": versus_unloaded,
        "share_of_decisions_loaded": sum(row["loaded_decisions"] for row in rows) / with_target if with_target else None,
        "share_of_decisions_within_range": sum(row["decisions_within_range"] for row in rows) / with_target if with_target else None,
        "cells": cells,
    }


def approach_difference(reward, reference, rng):
    """Reward arm minus reference in the loaded fathers' speed toward the
    mother, with a 95% bootstrap interval (percentile; episodes paired by
    seed). Resamples in which either arm has no loaded decision are
    counted and left out; without any defined resample there is no
    interval."""
    a, b = approach(reward), approach(reference)
    draws = rng.integers(len(reward), size=(RESAMPLES, len(reward)))
    samples = []
    for draw in draws:
        x, y = approach([reward[i] for i in draw]), approach([reference[i] for i in draw])
        if x is not None and y is not None:
            samples.append(x - y)
    interval = [float(v) for v in np.percentile(samples, [2.5, 97.5])] if samples else None
    return {
        "difference": None if a is None or b is None else float(a - b),
        "ci95": interval,
        "resamples_undefined": RESAMPLES - len(samples),
        "above_zero": bool(interval is not None and interval[0] > 0),
    }


def verdict(stage, reward, reference, reward_moves, reference_moves, rng):
    r, c = describe(reward), describe(reference)
    report = {
        "stage": stage,
        "reward": r,
        "reference": c,
        "movement": {"reward": movement(reward_moves), "reference": movement(reference_moves)},
    }
    speed = report["movement"]["reward"]["father_toward_loaded"]
    if stage == "early":
        no_more_food = r["energy_received_per_episode"] <= c["energy_received_per_episode"]
        # Without loaded decisions beyond the range the speed is undefined: not a reason to stop.
        no_return = speed is not None and speed < KILL_APPROACH_BELOW
        report["verdict"] = {
            "not_more_food_arrives": bool(no_more_food),
            "loaded_fathers_do_not_head_for_her": bool(no_return),
            "kill": bool(no_more_food and no_return),
        }
        return report
    food = difference(reward, reference, lambda row: row["energy_received"], rng)
    raised = difference(reward, reference, children, rng)
    moved = approach_difference(reward_moves, reference_moves, rng)
    ratio = r["energy_received_per_episode"] / c["energy_received_per_episode"] if c["energy_received_per_episode"] else None
    report["energy_received_difference"] = food
    report["energy_received_ratio"] = ratio
    report["children_difference"] = raised
    report["approach_difference"] = moved
    report["verdict"] = {
        "D0_reward_world_viable": bool(r["coexist"] >= VIABLE * r["episodes"]),
        "T1_more_food_arrives": bool(
            food["above_zero"] and r["energy_received_per_episode"] >= FOOD_RATIO * c["energy_received_per_episode"]
        ),
        "T2_more_children": raised["above_zero"],
    }
    report["verdict"]["pair_met"] = all(report["verdict"].values())
    # Read beside the verdict, not part of it.
    report["loaded_fathers_head_for_her_more_than_in_the_reference"] = moved["above_zero"]
    return report


def main():
    stage, pair = sys.argv[1:3]
    if stage not in SEEDS:
        raise SystemExit(f"unknown stage {stage}")
    reward, reward_moves = load(sys.argv[3], sys.argv[5], "reward", stage)
    reference, reference_moves = load(sys.argv[4], sys.argv[6], "reference", stage)
    report = verdict(stage, reward, reference, reward_moves, reference_moves, np.random.default_rng(0))
    (RESULTS / f"fathers_reward_{stage}_pair{pair}.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
