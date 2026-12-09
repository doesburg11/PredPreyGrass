"""The surplus screen (RESULTS.md, section 10): does giving to kin raise
children by a fifth when the old keep their hunting speed? The verdict.

    python -m predpreygrass.non_evolutionary.continuous_space.aging_family_provisioning.analysis.surplus_screen
"""

import json

import numpy as np

from predpreygrass.non_evolutionary.continuous_space.aging_family_provisioning.analysis.dependency_screen import (
    RESAMPLES,
    RESULTS,
    counts,
    load,
    viable,
)
from predpreygrass.non_evolutionary.continuous_space.aging_family_provisioning.analysis.giving_screen import transfers

SEEDS = list(range(6000, 6200))
MAX_COEXISTENCE_LOSS = 20  # episodes of 200
# The old keep their top speed longer (to 60, falling to 60% at 70), or for
# life. Passed to measure_lifespans.py with --set on top of the named
# settings, so that config_env.py is not edited while training runs use it.
SPEED = {
    "vigor": {"aging_predator_speed_decline_start": 6000, "aging_predator_speed_decline_end": 7000},
    "no_decline": {"aging_predator_speed_old_fraction": 1.0},
}
ARMS = {"reference": "FAMILIES", "give": "FAMILIES_GIVE"}
TESTED = "vigor"


def a_fifth_more(reference, give, rng):
    """Children reaching independence, giving arm against its reference,
    paired by seed: at least 20% more in whole children, and the 95%
    bootstrap interval of the difference per episode above 0."""
    a = np.array([row["children"]["all"]["independent"] for row in reference], dtype=float)
    b = np.array([row["children"]["all"]["independent"] for row in give], dtype=float)
    draws = rng.integers(len(a), size=(RESAMPLES, len(a)))
    differences = b[draws].mean(axis=1) - a[draws].mean(axis=1)
    low, high = np.percentile(differences, [2.5, 97.5])
    gate = a.sum() > 0 and 5 * int(b.sum()) >= 6 * int(a.sum())
    return {
        "reference_per_episode": float(a.mean()),
        "give_per_episode": float(b.mean()),
        "relative_gain": float(b.sum() / a.sum() - 1) if a.sum() else None,
        "at_least_20pct_up": bool(gate),
        "difference_ci95": [float(low), float(high)],
        "met": bool(gate and low > 0),
    }


def pair_report(reference, give, rng):
    report = {"reference": counts(reference), "give": counts(give) | transfers(give)}
    report["reference"]["energy_eaten_per_episode"] = sum(r["energy_eaten"] for r in reference) / len(reference)
    report["give"]["energy_eaten_per_episode"] = sum(r["energy_eaten"] for r in give) / len(give)
    report["give"]["children"] = a_fifth_more(reference, give, rng)
    report["verdict"] = {
        "H0_reference_viable": bool(viable(report["reference"])),
        "H1_children": bool(report["give"]["children"]["met"]),
        "H2_coexistence": bool(report["reference"]["coexist"] - report["give"]["coexist"] <= MAX_COEXISTENCE_LOSS),
    }
    report["verdict"]["passed"] = all(report["verdict"].values())
    return report


def main():
    from predpreygrass.non_evolutionary.continuous_space.aging_family_provisioning.config import config_env

    report = {}
    for name, speed in SPEED.items():
        rows = {
            arm: load(f"surplus_{name}_{arm}", settings, dict(getattr(config_env, settings), **speed), SEEDS)
            for arm, settings in ARMS.items()
        }
        report[name] = pair_report(rows["reference"], rows["give"], np.random.default_rng(0))
    report["tested"] = TESTED
    report["screen_passed"] = report[TESTED]["verdict"]["passed"]
    (RESULTS / "surplus_screen.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
