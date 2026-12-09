"""The delivery screen (RESULTS.md, section 19): one trained checkpoint
(section 16's reference run), three rules by which a father's surplus
reaches the mother (L0 lost, L1 as trained, L2 at once) in three worlds
(W1 today, W2 costly children, W3 slower mothers). No training.

    python -m predpreygrass.non_evolutionary.continuous_space.aging_family_provisioning.analysis.delivery_screen \
        play <world> <level> [--workers N]
    python -m predpreygrass.non_evolutionary.continuous_space.aging_family_provisioning.analysis.delivery_screen check

play runs measure_lifespans.py for one arm and writes
results/delivery_<world>_<level>.json; check reads all nine and writes
results/delivery_screen.json with the registered verdict.
"""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np

MODULE_DIR = Path(__file__).resolve().parent.parent
RESULTS = Path(__file__).resolve().parent / "results"
MODULE = "predpreygrass.non_evolutionary.continuous_space.aging_family_provisioning"
CHECKPOINT = MODULE_DIR / "runs" / "aging_continuous_2026-12-09_10-13-23_749675" / "checkpoint"
SEEDS = list(range(70000, 70200))
WORLDS = {
    "W1": {},
    "W2": {"dependency_cost": 0.01},
    "W3": {"dependency_carry_speed": 0.70},
}
LEVELS = {
    "L0": {"predator_father_provisioning_void": True},
    "L1": {},
    "L2": {"predator_father_provisioning_range": None, "predator_father_provisioning_carry": False},
}
# The checkpoint's own settings that the arms rely on (checked by check_checkpoint).
TRAINED = {
    "dependency_cost": 0.005,
    "dependency_carry_speed": 0.85,
    "predator_father_provisioning": "father",
    "predator_father_provisioning_keep": 12.0,
    "predator_father_provisioning_range": 100,
    "predator_father_provisioning_carry": True,
    "predator_father_provisioning_steer": False,
    "predator_father_provisioning_void": False,
    "predator_mate_sense": True,
}
VIABLE = 150  # V: episodes of 200 in which both species last, in L2
FOOD_RATIO = 1.25  # M: energy received, L2 over L1 (applied as 5/4)
CHILD_RATIO = 1.10  # C: children coming of age, L2 over L1 (applied as 11/10)
QUANTILES = (1 / 120, 119 / 120)  # C: central 98 1/3% interval (95% over three worlds)
RESAMPLES = 10_000


def overrides(world, level):
    return dict(WORLDS[world], **LEVELS[level])


def path(world, level):
    return RESULTS / f"delivery_{world}_{level}.json"


def check_checkpoint():
    from predpreygrass.non_evolutionary.continuous_space.aging_family_provisioning.checkpoints import checkpoint_env_config
    from predpreygrass.non_evolutionary.continuous_space.aging_family_provisioning.environment import DEFAULT_CONFIG

    # Settings the run did not save take the environment's defaults.
    config = dict(DEFAULT_CONFIG, **checkpoint_env_config(CHECKPOINT))
    for key, value in TRAINED.items():
        if config.get(key) != value:
            raise ValueError(f"the checkpoint's {key} is {config.get(key)!r}, not {value!r}")
    if config["predator_father_handover_reward"] != 0.0:
        raise ValueError("the checkpoint is not the reference run (it has the hand-over reward)")


def play(world, level, workers=10):
    check_checkpoint()
    out = path(world, level)
    out.unlink(missing_ok=True)
    command = [
        sys.executable, "-m", f"{MODULE}.measure_lifespans",
        "--settings", "base",
        "--checkpoint", str(CHECKPOINT),
        "--episodes", str(len(SEEDS)),
        "--seed", str(SEEDS[0]),
        "--workers", str(workers),
        "--out", str(out),
    ]
    for key, value in overrides(world, level).items():
        command += ["--set", f"{key}={json.dumps(value)}"]
    subprocess.run(command, check=True)


def load(world, level):
    summary = json.loads(path(world, level).read_text())
    if Path(summary["checkpoint"]).resolve() != CHECKPOINT.resolve():
        raise ValueError(f"{world} {level}: not the registered checkpoint")
    if summary["settings"] != "base" or summary["overrides"] != overrides(world, level):
        raise ValueError(f"{world} {level}: not the arm's settings")
    if [row["seed"] for row in summary["per_episode"]] != SEEDS:
        raise ValueError(f"{world} {level}: not the registered seeds")
    return summary["per_episode"]


def children(row):
    return row["children"]["cohort"]["independent"]


def died(row):
    cohort = row["children"]["cohort"]
    return cohort["hungry"] + cohort["orphaned"]


def describe(rows):
    n = len(rows)
    steps = sum(row["physics_steps"] for row in rows)
    births = sum(row["predator_births"] for row in rows)
    known = sum(children(row) + died(row) for row in rows)
    outcomes = {}
    for row in rows:
        outcomes[row["outcome"]] = outcomes.get(row["outcome"], 0) + 1
    return {
        "episodes": n,
        "coexist": outcomes.get("coexist", 0),
        "outcomes": outcomes,
        "children_independent_per_episode": sum(children(row) for row in rows) / n,
        "predator_births_per_episode": births / n,
        "children_independent_per_birth": sum(children(row) for row in rows) / births if births else None,
        "share_of_children_died_of_known_fates": sum(died(row) for row in rows) / known if known else None,
        "energy_received_per_episode": sum(row["energy_received"] for row in rows) / n,
        "energy_handed_over_per_episode": sum(row["energy_handed_over"] for row in rows) / n,
        "handed_over_not_received_per_episode": sum(row["energy_handed_over"] - row["energy_received"] for row in rows) / n,
        "discarded_without_recipient_per_episode": sum(row["energy_offered"] - row["energy_handed_over"] for row in rows) / n,
        "energy_eaten_per_episode": sum(row["energy_eaten"] for row in rows) / n,
        "mean_predators": sum(row["predator_steps"] for row in rows) / steps,
        "mean_prey": sum(row["prey_steps"] for row in rows) / steps,
        "mean_physics_steps": steps / n,
    }


def difference(a_rows, b_rows, value, rng, quantiles=(0.025, 0.975)):
    """Mean of value(row), a minus b, with a percentile bootstrap interval
    (resamples of seeds, paired by seed)."""
    a = np.array([value(row) for row in a_rows], dtype=float)
    b = np.array([value(row) for row in b_rows], dtype=float)
    if len(a) != len(b):
        raise ValueError("paired by seed: the arms must have the same episodes")
    paired = a - b  # one difference per seed; its resampled means
    draws = rng.integers(len(a), size=(RESAMPLES, len(a)))
    low, high = np.quantile(paired[draws].mean(axis=1), quantiles)
    return {"difference": float(a.mean() - b.mean()), "interval": [float(low), float(high)], "quantiles": list(quantiles)}


def judge(world_rows, rng):
    """The registered tests of one world from its three arms' rows."""
    d = {level: describe(rows) for level, rows in world_rows.items()}
    l1, l2 = d["L1"], d["L2"]
    food1, food2 = l1["energy_received_per_episode"], l2["energy_received_per_episode"]
    kids1, kids2 = l1["children_independent_per_episode"], l2["children_independent_per_episode"]
    main = difference(world_rows["L2"], world_rows["L1"], children, rng, QUANTILES)
    # The ratio bars on the totals (both arms have the same episodes), as
    # fractions: 1.25 = 5/4, 1.10 = 11/10. Children are integers, so C's bar
    # is exact (1.10 * total would round, Codex review).
    food_total1 = sum(row["energy_received"] for row in world_rows["L1"])
    food_total2 = sum(row["energy_received"] for row in world_rows["L2"])
    kids_total1 = sum(children(row) for row in world_rows["L1"])
    kids_total2 = sum(children(row) for row in world_rows["L2"])
    if len(world_rows["L1"]) != len(world_rows["L2"]):
        raise ValueError("the arms must have the same episodes")
    tests = {
        "V_viable": l2["coexist"] >= VIABLE,
        "M_more_food": food_total2 > food_total1 and (food_total1 == 0 or 4 * food_total2 >= 5 * food_total1),
        "C_more_children": main["interval"][0] > 0 and 10 * kids_total2 >= 11 * kids_total1,
    }
    tests = {key: bool(value) for key, value in tests.items()}
    return {
        "arms": d,
        "children_L2_minus_L1": main,
        "energy_received_ratio_L2_over_L1": food2 / food1 if food1 else None,
        "children_ratio_L2_over_L1": kids2 / kids1 if kids1 else None,
        # Reported, not tested.
        "children_L1_minus_L0": difference(world_rows["L1"], world_rows["L0"], children, rng),
        "children_L2_minus_L0": difference(world_rows["L2"], world_rows["L0"], children, rng),
        "tests": tests,
        "passes": all(tests.values()),
    }


def verdict(rows):
    """rows: {world: {level: per-episode rows}}. One random generator,
    seed 0, used for the worlds in order W1, W2, W3."""
    rng = np.random.default_rng(0)
    worlds = {world: judge(rows[world], rng) for world in WORLDS}
    passing = [world for world, result in worlds.items() if result["passes"]]
    return {"worlds": worlds, "passing_worlds": passing, "passed": bool(passing)}


def check():
    rows = {world: {level: load(world, level) for level in LEVELS} for world in WORLDS}
    report = verdict(rows)
    (RESULTS / "delivery_screen.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"passing_worlds": report["passing_worlds"], "passed": report["passed"]}))


def main():
    command = sys.argv[1] if len(sys.argv) > 1 else ""
    if command == "play":
        world, level = sys.argv[2:4]
        if world not in WORLDS or level not in LEVELS:
            raise SystemExit(f"unknown arm {world} {level}")
        workers = int(sys.argv[sys.argv.index("--workers") + 1]) if "--workers" in sys.argv else 10
        play(world, level, workers)
    elif command == "check":
        check()
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
