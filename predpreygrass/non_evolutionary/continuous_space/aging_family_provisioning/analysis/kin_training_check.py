"""The kin training experiment (RESULTS.md, section 9): the halfway check
and the end tests of one pair of runs, from summaries of their checkpoints
written by measure_lifespans.py (with --settings base).

    python -m predpreygrass.non_evolutionary.continuous_space.aging_family_provisioning.analysis.kin_training_check \
        halfway|final <pair number> <treatment summary> <control summary>
"""

import json
import sys
from pathlib import Path

import numpy as np

RESULTS = Path(__file__).resolve().parent / "results"
SEEDS = {"halfway": list(range(3000, 3100)), "final": list(range(4000, 4200))}
ITERATION = {"halfway": "iter_001500", "final": "checkpoint"}  # the checkpoint folder's name
KILL_BELOW = 8.0  # energy received per episode, halfway
NEEDED = 15.0  # energy received per episode, at the end
RESAMPLES = 10_000
MIN_SAMPLES = 200  # samples with kin alive needed in each arm for T1


def load(path, arm, stage):
    """The summary's per-episode rows, after checking the registered
    sample: the stage's checkpoint of a run trained with the arm's
    settings, played with those settings and the stage's seeds."""
    from predpreygrass.non_evolutionary.continuous_space.aging_family_provisioning.checkpoints import run_settings
    from predpreygrass.non_evolutionary.continuous_space.aging_family_provisioning.config import config_env

    summary = json.loads(Path(path).read_text())
    expected = dict(config_env.config_env, **{"treatment": config_env.TRAIN_KIN, "control": config_env.TRAIN_KIN_CONTROL}[arm])
    trained = run_settings(summary["checkpoint"])
    if trained is None or trained["config_env"] != json.loads(json.dumps(expected)):
        raise ValueError(f"{path}: the run was not trained with the {arm} settings")
    from predpreygrass.non_evolutionary.continuous_space.aging_family_provisioning.config.config_ppo import config_ppo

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


def near_share(rows):
    """Of the samples of post-fertile predators with a kin target alive,
    the share with it within 100 units (None without such samples)."""
    alive = sum(row["elders"][1] for row in rows)
    return sum(row["elders"][2] for row in rows) / alive if alive else None


def describe(rows):
    return {
        "episodes": len(rows),
        "coexist": sum(row["outcome"] == "coexist" for row in rows),
        "energy_received_per_episode": sum(row["energy_received"] for row in rows) / len(rows),
        "energy_offered_per_episode": sum(row["energy_offered"] for row in rows) / len(rows),
        "near_share": near_share(rows),
        "elder_samples_with_kin": sum(row["elders"][1] for row in rows),
        "elder_samples": sum(row["elders"][0] for row in rows),
        "children_independent_per_episode": sum(row["children"]["all"]["independent"] for row in rows) / len(rows),
        "predator_births_per_episode": sum(row["predator_births"] for row in rows) / len(rows),
        "mean_predators": sum(row["predator_steps"] for row in rows) / sum(row["physics_steps"] for row in rows),
        "mean_prey": sum(row["prey_steps"] for row in rows) / sum(row["physics_steps"] for row in rows),
    }


def near_difference(treatment, control, rng):
    """Treatment minus control in near_share, with a 95% bootstrap
    interval (episodes resampled within each arm). Not above zero if an arm
    has fewer than MIN_SAMPLES samples with kin alive; a resample that
    leaves an arm without such samples counts as the worst case, -1."""
    def pairs(rows):
        return np.array([row["elders"][1:] for row in rows], dtype=float)

    a, b = pairs(treatment), pairs(control)
    samples = [int(a[:, 0].sum()), int(b[:, 0].sum())]
    if min(samples) == 0:
        return {"difference": None, "ci95": None, "samples_with_kin": samples, "above_zero": False}
    draws, undefined = [], 0
    for _ in range(RESAMPLES):
        x = a[rng.integers(len(a), size=len(a))].sum(axis=0)
        y = b[rng.integers(len(b), size=len(b))].sum(axis=0)
        if x[0] and y[0]:
            draws.append(x[1] / x[0] - y[1] / y[0])
        else:
            undefined += 1
            draws.append(-1.0)
    low, high = np.percentile(draws, [2.5, 97.5])
    difference = a[:, 1].sum() / a[:, 0].sum() - b[:, 1].sum() / b[:, 0].sum()
    return {
        "difference": float(difference),
        "ci95": [float(low), float(high)],
        "samples_with_kin": samples,
        "undefined_resamples": undefined,
        "above_zero": bool(low > 0 and min(samples) >= MIN_SAMPLES),
    }


def verdict(stage, treatment, control, rng):
    t, c = describe(treatment), describe(control)
    report = {"stage": stage, "treatment": t, "control": c}
    if stage == "halfway":
        no_food = t["energy_received_per_episode"] < KILL_BELOW
        no_nearer = t["near_share"] is None or c["near_share"] is None or t["near_share"] <= c["near_share"]
        report["verdict"] = {"too_little_food_arrives": bool(no_food), "not_nearer_to_kin": bool(no_nearer), "kill": bool(no_food and no_nearer)}
    else:
        near = near_difference(treatment, control, rng)
        report["near_difference"] = near
        food = t["energy_received_per_episode"] >= NEEDED
        report["verdict"] = {"T1_nearer_to_kin": near["above_zero"], "T2_food_arrives": bool(food), "pair_met": bool(near["above_zero"] and food)}
    return report


def main():
    stage, pair, treatment_path, control_path = sys.argv[1:5]
    report = verdict(stage, load(treatment_path, "treatment", stage), load(control_path, "control", stage), np.random.default_rng(0))
    (RESULTS / f"kin_training_{stage}_pair{pair}.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
