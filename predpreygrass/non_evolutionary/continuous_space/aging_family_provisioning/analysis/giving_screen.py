"""Rung 2's best-case screen (RESULTS.md, section 5): the verdict, from
summaries written by measure_lifespans.py.

    python -m predpreygrass.non_evolutionary.continuous_space.aging_family_provisioning.analysis.giving_screen
"""

import json

import numpy as np

from predpreygrass.non_evolutionary.continuous_space.aging_family_provisioning.analysis.dependency_screen import (
    CONFIRM_SEEDS,
    RESULTS,
    counts,
    load,
    more_children,
)

REFERENCE = ("give_reference", "DEPENDENTS_MAIN")
ARMS = (("give", "GIVE"), ("give_keep_satiation", "GIVE_KEEP_SATIATION"), ("give_local", "GIVE_LOCAL"), ("give_any", "GIVE_ANY"))
MAX_COEXISTENCE_LOSS = 20  # H2, episodes of 200


def transfers(rows):
    eaten = sum(row["energy_eaten"] for row in rows)
    received = sum(row["energy_received"] for row in rows)
    offered = sum(row["energy_offered"] for row in rows)
    return {
        "transfers_per_episode": sum(row["transfers"] for row in rows) / len(rows),
        "energy_offered_per_episode": offered / len(rows),
        "energy_received_per_episode": received / len(rows),
        "received_share_of_intake": received / (eaten + received) if eaten + received else None,
        "share_of_transfers_without_recipient": (
            sum(row["transfers_without_recipient"] for row in rows) / sum(row["transfers"] for row in rows)
            if sum(row["transfers"] for row in rows)
            else None
        ),
        "post_fertile_share_of_predator_time": sum(r["post_fertile_steps"] for r in rows) / sum(r["predator_steps"] for r in rows),
        "fostered_per_episode": {
            reason: sum(row.get("fostered", {}).get(reason, 0) for row in rows) / len(rows) for reason in ("short", "orphan")
        },
    }


def main(reference=REFERENCE, arms=ARMS, out="giving_screen"):
    """The first of arms is the tested one; the others are reported."""
    from predpreygrass.non_evolutionary.continuous_space.aging_family_provisioning.config import config_env

    reference = load(reference[0], reference[1], getattr(config_env, reference[1]), CONFIRM_SEEDS)
    report = {"reference": counts(reference)}
    for name, settings in arms:
        rows = load(name, settings, getattr(config_env, settings), CONFIRM_SEEDS)
        # A fresh generator per arm: the same resamples whatever the order.
        children = more_children(reference, rows, np.random.default_rng(0))
        report[name] = counts(rows) | transfers(rows) | {"children": children}
    main_arm = report[arms[0][0]]
    h1 = main_arm["children"]["met"]
    h2 = report["reference"]["coexist"] - main_arm["coexist"] <= MAX_COEXISTENCE_LOSS
    report["verdict"] = {"H1_children": bool(h1), "H2_coexistence": bool(h2), "screen_passed": bool(h1 and h2)}
    (RESULTS / f"{out}.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
