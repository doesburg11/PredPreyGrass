"""The founding-families screen (RESULTS.md, section 7): the verdict, from
summaries written by measure_lifespans.py.

    python -m predpreygrass.non_evolutionary.continuous_space.aging_family_provisioning.analysis.families_screen
"""

import json

import numpy as np

from predpreygrass.non_evolutionary.continuous_space.aging_family_provisioning.analysis.dependency_screen import (
    CONFIRM_SEEDS,
    RESULTS,
    counts,
    load,
    more_children,
    viable,
)
from predpreygrass.non_evolutionary.continuous_space.aging_family_provisioning.analysis.giving_screen import transfers

REFERENCE = ("fam_reference", "FAMILIES")
TESTED = (("fam_give", "FAMILIES_GIVE"), ("fam_foster", "FAMILIES_FOSTER"))
REPORTED = (
    ("fam_give_local", "FAMILIES_GIVE_LOCAL"),
    ("fam_foster_local", "FAMILIES_FOSTER_LOCAL"),
    ("fam_give_any", "FAMILIES_GIVE_ANY"),
    ("fam_foster_any", "FAMILIES_FOSTER_ANY"),
)
LEVEL = 97.5  # two tested arms: each interval at 97.5%
MAX_COEXISTENCE_LOSS = 20  # episodes of 200


def main():
    from predpreygrass.non_evolutionary.continuous_space.aging_family_provisioning.config import config_env

    reference = load(REFERENCE[0], REFERENCE[1], getattr(config_env, REFERENCE[1]), CONFIRM_SEEDS)
    report = {"reference": counts(reference)}
    for name, settings in TESTED + REPORTED:
        rows = load(name, settings, getattr(config_env, settings), CONFIRM_SEEDS)
        children = more_children(reference, rows, np.random.default_rng(0), LEVEL)
        report[name] = counts(rows) | transfers(rows) | {"children": children}
    h0 = viable(report["reference"])
    arms = {}
    for name, _ in TESTED:
        h1 = report[name]["children"]["met"]
        h2 = report["reference"]["coexist"] - report[name]["coexist"] <= MAX_COEXISTENCE_LOSS
        arms[name] = {"H1_children": bool(h1), "H2_coexistence": bool(h2), "met": bool(h1 and h2)}
    report["verdict"] = {
        "H0_reference_viable": bool(h0),
        "arms": arms,
        "screen_passed": bool(h0 and any(arm["met"] for arm in arms.values())),
    }
    (RESULTS / "families_screen.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
