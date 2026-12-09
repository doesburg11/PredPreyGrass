"""The fathers training (RESULTS.md, section 14): the early check and the
end tests of one pair of runs, from summaries of their checkpoints written
by measure_lifespans.py (with --settings base).

    python -m predpreygrass.non_evolutionary.continuous_space.aging_family_provisioning.analysis.fathers_training_check \
        early|final|final_at_1000 <pair number> <treatment summary> <control summary>
"""

import json
import sys
from pathlib import Path

import numpy as np

RESULTS = Path(__file__).resolve().parent / "results"
# final_at_1000: the end tests on the checkpoint of iteration 1,000 (pair 2,
# by the amendment of 2026-12-08 in section 14).
SEEDS = {"early": list(range(11000, 11100)), "final": list(range(12000, 12200)), "final_at_1000": list(range(12000, 12200))}
ITERATION = {"early": "iter_001000", "final": "checkpoint", "final_at_1000": "iter_001000"}  # the checkpoint folder's name
KILL_BELOW = 15.0  # energy received per episode, early
NEEDED = 40.0  # energy received per episode, at the end
RESAMPLES = 10_000


def load(path, arm, stage):
    """The summary's per-episode rows, after checking the registered
    sample: the stage's checkpoint of a run trained with the arm's
    settings, played with those settings and the stage's seeds."""
    from predpreygrass.non_evolutionary.continuous_space.aging_family_provisioning.checkpoints import run_settings
    from predpreygrass.non_evolutionary.continuous_space.aging_family_provisioning.config import config_env
    from predpreygrass.non_evolutionary.continuous_space.aging_family_provisioning.config.config_ppo import config_ppo

    summary = json.loads(Path(path).read_text())
    arms = {"treatment": config_env.TRAIN_FATHERS, "control": config_env.TRAIN_FATHERS_CONTROL}
    expected = dict(config_env.config_env, **arms[arm])
    trained = run_settings(summary["checkpoint"])
    if trained is None or trained["config_env"] != json.loads(json.dumps(expected)):
        raise ValueError(f"{path}: the run was not trained with the {arm} settings")
    registered = dict(config_ppo, iterations=3000, num_env_runners=14, init_checkpoint=None, frozen_policies=[])
    for key, value in registered.items():
        if not key.endswith("_dir") and trained["config_ppo"].get(key) != value:
            raise ValueError(f"{path}: the run's PPO setting {key} is not the registered one")
    if Path(summary["checkpoint"]).name != ITERATION[stage]:
        raise ValueError(f"{path}: not the {stage} checkpoint")
    if summary["settings"] != "base" or summary["overrides"]:
        raise ValueError(f"{path}: must be played with the run's own settings")
    if [row["seed"] for row in summary["per_episode"]] != SEEDS[stage]:
        raise ValueError(f"{path}: not the registered seeds")
    return summary["per_episode"]


def children(row):
    return row["children"]["all"]["independent"]


def describe(rows):
    return {
        "episodes": len(rows),
        "coexist": sum(row["outcome"] == "coexist" for row in rows),
        "energy_received_per_episode": sum(row["energy_received"] for row in rows) / len(rows),
        "energy_handed_over_per_episode": sum(row["energy_handed_over"] for row in rows) / len(rows),
        "energy_offered_per_episode": sum(row["energy_offered"] for row in rows) / len(rows),
        "children_independent_per_episode": sum(children(row) for row in rows) / len(rows),
        "predator_births_per_episode": sum(row["predator_births"] for row in rows) / len(rows),
        "mean_predators": sum(row["predator_steps"] for row in rows) / sum(row["physics_steps"] for row in rows),
        "mean_prey": sum(row["prey_steps"] for row in rows) / sum(row["physics_steps"] for row in rows),
    }


def difference(treatment, control, value, rng):
    """Treatment minus control in the mean per episode of value(row), with
    a 95% bootstrap interval (percentile; episodes paired by seed)."""
    a = np.array([value(row) for row in treatment], dtype=float)
    b = np.array([value(row) for row in control], dtype=float)
    draws = rng.integers(len(a), size=(RESAMPLES, len(a)))
    low, high = np.percentile(a[draws].mean(axis=1) - b[draws].mean(axis=1), [2.5, 97.5])
    return {"difference": float(a.mean() - b.mean()), "ci95": [float(low), float(high)], "above_zero": bool(low > 0)}


def verdict(stage, treatment, control, rng):
    t, c = describe(treatment), describe(control)
    report = {"stage": stage, "treatment": t, "control": c}
    if stage == "early":
        no_food = t["energy_received_per_episode"] < KILL_BELOW
        no_more = t["energy_handed_over_per_episode"] <= c["energy_handed_over_per_episode"]
        report["verdict"] = {
            "too_little_food_arrives": bool(no_food),
            "not_more_handed_over": bool(no_more),
            "kill": bool(no_food and no_more),
        }
    else:
        handed = difference(treatment, control, lambda row: row["energy_handed_over"], rng)
        raised = difference(treatment, control, children, rng)
        report["handed_over_difference"] = handed
        report["children_difference"] = raised
        food = t["energy_received_per_episode"] >= NEEDED
        report["verdict"] = {
            "F1_food_arrives": bool(food),
            "F2_more_handed_over": handed["above_zero"],
            "F3_more_children": raised["above_zero"],
        }
        report["verdict"]["pair_met"] = all(report["verdict"].values())
    return report


def main():
    stage, pair, treatment_path, control_path = sys.argv[1:5]
    if stage not in SEEDS:
        raise SystemExit(f"unknown stage {stage}")
    report = verdict(stage, load(treatment_path, "treatment", stage), load(control_path, "control", stage), np.random.default_rng(0))
    (RESULTS / f"fathers_training_{stage}_pair{pair}.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
