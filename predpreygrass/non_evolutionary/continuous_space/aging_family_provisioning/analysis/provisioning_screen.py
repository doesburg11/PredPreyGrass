"""The provisioning screen's verdict (RESULTS.md, section 3) from the
summaries written by measure_lifespans.py.

    python -m predpreygrass.non_evolutionary.continuous_space.aging_family_provisioning.analysis.provisioning_screen
"""

import json
from pathlib import Path

import numpy as np

RESULTS = Path(__file__).resolve().parent / "results"
REFERENCE = "screen_aging"
ARMS = ("screen_provision_descendant", "screen_provision_descendant_local", "screen_provision_any")
# The settings each summary must have been made with (config/config_env.py).
SETTINGS = {
    "screen_aging": "AGING",
    "screen_provision_descendant": "PROVISION_DESCENDANT",
    "screen_provision_descendant_local": "PROVISION_DESCENDANT_LOCAL",
    "screen_provision_any": "PROVISION_ANY",
}
EPISODES = 200  # seeds 0 to 199
RESAMPLES = 10_000
MAX_COEXISTENCE_LOSS = 10  # H2, episodes of 200


def rows(name, checkpoint=None):
    """The summary's per-episode rows by seed, after checking that it is
    the registered sample: the arm's settings as they are now in
    config_env.py, the same checkpoint in every arm, and seeds 0 to 199 once
    each."""
    from predpreygrass.non_evolutionary.continuous_space.aging_family_provisioning.config import config_env

    summary = json.loads((RESULTS / f"{name}.json").read_text())
    if summary["settings"] != SETTINGS[name] or summary["overrides"] != getattr(config_env, SETTINGS[name]):
        raise ValueError(f"{name}: not made with the settings {SETTINGS[name]}")
    if checkpoint is not None and summary["checkpoint"] != checkpoint:
        raise ValueError(f"{name}: another checkpoint than the reference's")
    seeds = [row["seed"] for row in summary["per_episode"]]
    if seeds != list(range(EPISODES)):
        raise ValueError(f"{name}: needs seeds 0 to {EPISODES - 1}, once each")
    return {row["seed"]: row for row in summary["per_episode"]}, summary["checkpoint"]


def births_gate(reference_total, total):
    """H1's size condition, in whole births: at least 10% more."""
    return reference_total > 0 and 10 * total >= 11 * reference_total


def compare(reference, arm, rng):
    """Predator births per episode, arm against reference, paired by seed."""
    seeds = sorted(reference)
    if sorted(arm) != seeds:
        raise ValueError("the arms do not cover the same seeds")
    ref = np.array([reference[seed]["predator_births"] for seed in seeds], dtype=float)
    new = np.array([arm[seed]["predator_births"] for seed in seeds], dtype=float)
    draws = rng.integers(len(seeds), size=(RESAMPLES, len(seeds)))
    differences = new[draws].mean(axis=1) - ref[draws].mean(axis=1)
    low, high = np.percentile(differences, [2.5, 97.5])
    coexist = lambda table: sum(row["outcome"] == "coexist" for row in table.values())  # noqa: E731
    eaten = sum(row["energy_eaten"] for row in arm.values())
    received = sum(row["energy_received"] for row in arm.values())
    offered = sum(row["energy_offered"] for row in arm.values())
    transfers = sum(row["transfers"] for row in arm.values())
    return {
        "episodes": len(seeds),
        "reference_births_per_episode": float(ref.mean()),
        "births_per_episode": float(new.mean()),
        "difference": float(new.mean() - ref.mean()),
        "relative_gain": float(new.mean() / ref.mean() - 1) if ref.sum() else None,
        "births_at_least_10pct_up": births_gate(int(ref.sum()), int(new.sum())),
        "difference_ci95": [float(low), float(high)],
        "reference_coexist": coexist(reference),
        "coexist": coexist(arm),
        "energy_received_share_of_intake": received / (eaten + received) if eaten + received else None,
        "energy_received_per_episode": received / len(seeds),
        "share_of_offered_energy_received": received / offered if offered else None,
        "transfers_per_episode": transfers / len(seeds),
        "share_of_transfers_without_recipient": (
            sum(row["transfers_without_recipient"] for row in arm.values()) / transfers if transfers else None
        ),
        "mean_predators": sum(r["predator_steps"] for r in arm.values()) / sum(r["physics_steps"] for r in arm.values()),
        "reference_mean_predators": sum(r["predator_steps"] for r in reference.values())
        / sum(r["physics_steps"] for r in reference.values()),
        "post_fertile_share_of_predator_time": sum(r["post_fertile_steps"] for r in arm.values())
        / sum(r["predator_steps"] for r in arm.values()),
    }


def main():
    rng = np.random.default_rng(0)
    from predpreygrass.non_evolutionary.continuous_space.aging_family_provisioning.measure_lifespans import BE01

    reference, checkpoint = rows(REFERENCE, str(BE01))  # the registered policies
    report = {arm: compare(reference, rows(arm, checkpoint)[0], rng) for arm in ARMS}
    main_arm = report[ARMS[0]]
    h1 = main_arm["births_at_least_10pct_up"] and main_arm["difference_ci95"][0] > 0
    h2 = main_arm["reference_coexist"] - main_arm["coexist"] <= MAX_COEXISTENCE_LOSS
    report["verdict"] = {"H1_births": bool(h1), "H2_coexistence": bool(h2), "screen_passed": bool(h1 and h2)}
    (RESULTS / "provisioning_screen.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
