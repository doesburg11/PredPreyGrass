"""The hand-over reward where children cost more (RESULTS.md, section 21):
the early check and the end tests of one pair of runs, a run with the
reward (TRAIN_FATHERS_COSTLY_REWARD) and a reference without it
(TRAIN_FATHERS_COSTLY) trained beside it.

Per arm two files: a summary of measure_lifespans.py (--settings base) and
the per-episode rows of analysis/fathers_return.py play.

    python -m predpreygrass.non_evolutionary.continuous_space.aging_family_provisioning.analysis.fathers_reward_costly_check \
        early|final <pair number> <reward summary> <reference summary> <reward return rows> <reference return rows>
"""

import json
import sys
from pathlib import Path

import numpy as np

from predpreygrass.non_evolutionary.continuous_space.aging_family_provisioning.analysis import fathers_reward_check as section16

RESULTS = Path(__file__).resolve().parent / "results"
ITERATIONS = 1000  # per run
ITERATION = {"early": "iter_000300", "final": "checkpoint"}  # the checkpoint folder's name
# measure_lifespans and fathers_return seeds, per pair and stage.
SEEDS = {
    (1, "early"): list(range(71000, 71100)),
    (1, "final"): list(range(72000, 72200)),
    (2, "early"): list(range(73000, 73100)),
    (2, "final"): list(range(74000, 74200)),
}
RETURN_SEEDS = {
    (1, "early"): list(range(71100, 71150)),
    (1, "final"): list(range(72200, 72300)),
    (2, "early"): list(range(73100, 73150)),
    (2, "final"): list(range(74200, 74300)),
}
KILL_APPROACH_BELOW = 0.12  # (a): the loaded fathers' speed toward the mother, share of top speed
KILL_LIVING_BELOW = 50  # (b): episodes of 100 in which both species last, in both arms
VIABLE = 150  # D0: episodes of 200 in which both species last, reward arm
RESAMPLES = 10_000
ARMS = ("reward", "reference")


def arm_settings(arm):
    from predpreygrass.non_evolutionary.continuous_space.aging_family_provisioning.config import config_env

    return {"reward": config_env.TRAIN_FATHERS_COSTLY_REWARD, "reference": config_env.TRAIN_FATHERS_COSTLY}[arm]


def check_run(path, checkpoint, arm, stage):
    """The checkpoint must be the stage's, of a run trained with the arm's
    settings and the registered PPO settings."""
    from predpreygrass.non_evolutionary.continuous_space.aging_family_provisioning.checkpoints import run_settings
    from predpreygrass.non_evolutionary.continuous_space.aging_family_provisioning.config import config_env
    from predpreygrass.non_evolutionary.continuous_space.aging_family_provisioning.config.config_ppo import config_ppo

    expected = dict(config_env.config_env, **arm_settings(arm))
    trained = run_settings(checkpoint)
    if trained is None or trained["config_env"] != json.loads(json.dumps(expected)):
        raise ValueError(f"{path}: the run was not trained with the {arm} settings")
    registered = dict(config_ppo, iterations=ITERATIONS, num_env_runners=14, init_checkpoint=None, frozen_policies=[])
    for key, value in registered.items():
        if not key.endswith("_dir") and trained["config_ppo"].get(key) != value:
            raise ValueError(f"{path}: the run's PPO setting {key} is not the registered one")
    if Path(checkpoint).name != ITERATION[stage]:
        raise ValueError(f"{path}: not the {stage} checkpoint")


def load(summary_path, return_path, arm, pair, stage):
    summary = json.loads(Path(summary_path).read_text())
    returned = json.loads(Path(return_path).read_text())
    check_run(summary_path, summary["checkpoint"], arm, stage)
    check_run(return_path, returned["checkpoint"], arm, stage)
    if Path(summary["checkpoint"]).resolve() != Path(returned["checkpoint"]).resolve():
        raise ValueError(f"{arm}: the two files are not of the same checkpoint")
    if summary["settings"] != "base" or summary["overrides"]:
        raise ValueError(f"{summary_path}: must be played with the run's own settings")
    if [row["seed"] for row in summary["per_episode"]] != SEEDS[(pair, stage)]:
        raise ValueError(f"{summary_path}: not the registered seeds")
    if [row["seed"] for row in returned["per_episode"]] != RETURN_SEEDS[(pair, stage)]:
        raise ValueError(f"{return_path}: not the registered seeds")
    return summary["per_episode"], returned["per_episode"]


def children(row):
    """The tested measure: children of the cohort that came of age."""
    return row["children"]["cohort"]["independent"]


def children_all(row):
    """Section 16's measure, reported only."""
    return row["children"]["all"]["independent"]


def describe(rows):
    n = len(rows)
    steps = sum(row["physics_steps"] for row in rows)
    births = sum(row["predator_births"] for row in rows)
    cohort = [row["children"]["cohort"] for row in rows]
    died = sum(c["hungry"] + c["orphaned"] for c in cohort)
    known = died + sum(c["independent"] for c in cohort)
    outcomes = {}
    for row in rows:
        outcomes[row["outcome"]] = outcomes.get(row["outcome"], 0) + 1
    return {
        "episodes": n,
        "coexist": outcomes.get("coexist", 0),
        "outcomes": outcomes,
        "energy_received_per_episode": sum(row["energy_received"] for row in rows) / n,
        "energy_handed_over_per_episode": sum(row["energy_handed_over"] for row in rows) / n,
        "handed_over_not_received_per_episode": sum(row["energy_handed_over"] - row["energy_received"] for row in rows) / n,
        "energy_eaten_per_episode": sum(row["energy_eaten"] for row in rows) / n,
        "children_independent_per_episode": sum(children(row) for row in rows) / n,
        "children_independent_all_per_episode": sum(children_all(row) for row in rows) / n,
        "predator_births_per_episode": births / n,
        # Cohort children coming of age over all births (also those too late
        # for the cohort): not a survival probability.
        "cohort_independent_per_all_births": sum(children(row) for row in rows) / births if births else None,
        "share_of_children_died_of_known_fates": died / known if known else None,
        "mean_predators": sum(row["predator_steps"] for row in rows) / steps,
        "mean_prey": sum(row["prey_steps"] for row in rows) / steps,
    }


def difference(reward, reference, value, rng):
    """Reward arm minus reference in the mean per episode of value(row),
    with a 95% percentile bootstrap interval of the paired per-seed
    differences."""
    if [row["seed"] for row in reward] != [row["seed"] for row in reference]:
        raise ValueError("paired by seed: the arms must have the same seeds in the same order")
    paired = np.array([value(a) - value(b) for a, b in zip(reward, reference)], dtype=float)
    draws = rng.integers(len(paired), size=(RESAMPLES, len(paired)))
    low, high = np.quantile(paired[draws].mean(axis=1), [0.025, 0.975])
    return {"difference": float(paired.mean()), "ci95": [float(low), float(high)], "above_zero": bool(low > 0)}


def verdict(stage, reward, reference, reward_moves, reference_moves, rng):
    r, c = describe(reward), describe(reference)
    report = {
        "stage": stage,
        "reward": r,
        "reference": c,
        "movement": {"reward": section16.movement(reward_moves), "reference": section16.movement(reference_moves)},
    }
    speed = report["movement"]["reward"]["father_toward_loaded"]
    food_r = sum(row["energy_received"] for row in reward)
    food_c = sum(row["energy_received"] for row in reference)
    if stage == "early":
        no_more_food = food_r <= food_c
        # Without loaded decisions beyond the range the speed is undefined: not a reason to stop.
        no_return = speed is not None and speed < KILL_APPROACH_BELOW
        not_living = r["coexist"] < KILL_LIVING_BELOW and c["coexist"] < KILL_LIVING_BELOW
        report["verdict"] = {
            "a_not_more_food_arrives": bool(no_more_food),
            "a_loaded_fathers_do_not_head_for_her": bool(no_return),
            "b_no_living_world_in_either_arm": bool(not_living),
            "kill": bool((no_more_food and no_return) or not_living),
        }
        return report
    food = difference(reward, reference, lambda row: row["energy_received"], rng)
    raised = difference(reward, reference, children, rng)
    raised_all = difference(reward, reference, children_all, rng)
    moved = section16.approach_difference(reward_moves, reference_moves, rng)
    report["energy_received_difference"] = food
    report["energy_received_ratio"] = food_r / food_c if food_c else None
    report["children_difference"] = raised
    report["children_all_difference"] = raised_all  # reported only
    report["approach_difference"] = moved
    report["verdict"] = {
        "D0_reward_world_viable": bool(r["coexist"] >= VIABLE),
        # 1.25 as 5/4 on the totals (same episodes in both arms).
        "T1_more_food_arrives": bool(food["above_zero"] and (food_c == 0 or 4 * food_r >= 5 * food_c)),
        "T2_more_children": raised["above_zero"],
    }
    report["verdict"]["pair_met"] = all(report["verdict"].values())
    # Read beside the verdict, not part of it.
    report["loaded_fathers_head_for_her_more_than_in_the_reference"] = moved["above_zero"]
    return report


def main():
    stage, pair = sys.argv[1], int(sys.argv[2])
    if (pair, stage) not in SEEDS:
        raise SystemExit(f"unknown stage {stage} or pair {pair}")
    reward, reward_moves = load(sys.argv[3], sys.argv[5], "reward", pair, stage)
    reference, reference_moves = load(sys.argv[4], sys.argv[6], "reference", pair, stage)
    report = verdict(stage, reward, reference, reward_moves, reference_moves, np.random.default_rng(0))
    (RESULTS / f"fathers_reward_costly_{stage}_pair{pair}.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report["verdict"], indent=2))


if __name__ == "__main__":
    main()
