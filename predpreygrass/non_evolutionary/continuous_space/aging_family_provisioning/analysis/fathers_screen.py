"""The fathers screen (RESULTS.md, section 11): with two sexes and slowed
carrying mothers, does a father's surplus raise children by a fifth?

    python -m predpreygrass.non_evolutionary.continuous_space.aging_family_provisioning.analysis.fathers_screen pilot
    python -m predpreygrass.non_evolutionary.continuous_space.aging_family_provisioning.analysis.fathers_screen main
    python -m predpreygrass.non_evolutionary.continuous_space.aging_family_provisioning.analysis.fathers_screen direct   (section 12)

Summaries are made by measure_lifespans.py with --settings SEXES and one
--set per key of the arm (ARMS, and dependency_carry_speed).
"""

import json
import sys

import numpy as np

from predpreygrass.non_evolutionary.continuous_space.aging_family_provisioning.analysis.dependency_screen import (
    RESAMPLES,
    RESULTS,
    counts,
    load,
    viable,
)
from predpreygrass.non_evolutionary.continuous_space.aging_family_provisioning.analysis.surplus_screen import pair_report

PILOT_SEEDS = list(range(7000, 7050))
SEEDS = list(range(8000, 8200))
HANDICAPS = {"h70": 0.7, "h85": 0.85}  # in the order of preference
_RULE = {"predator_father_provisioning": "father", "predator_father_provisioning_keep": 12.0}
# Arms in the chosen world; each giving arm is compared with "reference".
ARMS = {
    "reference": {},
    "father": _RULE,  # the tested arm
    "any_male": dict(_RULE, predator_father_provisioning="any_male"),
    "father_local": dict(_RULE, predator_father_provisioning_range=100),
}
# The world without a handicap: its own reference and the tested rule.
NO_HANDICAP = {"h100_reference": {}, "h100_father": _RULE}
TESTED = "father"


def _rows(name, extra, seeds):
    from predpreygrass.non_evolutionary.continuous_space.aging_family_provisioning.config.config_env import SEXES

    return load(f"fathers_{name}", "SEXES", dict(SEXES, **extra), seeds)


def outcomes(rows):
    tally = {}
    for row in rows:
        tally[row["outcome"]] = tally.get(row["outcome"], 0) + 1
    return tally


def pilot_report():
    """The reference per handicap, and the first viable one (or None)."""
    cells = {}
    for name, speed in HANDICAPS.items():
        rows = _rows(f"pilot_{name}", {"dependency_carry_speed": speed}, PILOT_SEEDS)
        cells[name] = counts(rows) | {"outcomes": outcomes(rows)}
    passes = {name: bool(viable(c)) for name, c in cells.items()}
    return {"cells": cells, "viable": passes, "chosen": next((name for name in HANDICAPS if passes[name]), None)}


def pilot():
    report = pilot_report()
    (RESULTS / "fathers_pilot.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


def main():
    chosen = pilot_report()["chosen"]  # worked out again from the pilot's summaries
    if chosen is None:
        raise ValueError("the pilot chose no handicap: the main runs are not registered")
    speed = {"dependency_carry_speed": HANDICAPS[chosen]}
    rows = {name: _rows(name, dict(extra, **speed), SEEDS) for name, extra in ARMS.items()}
    rows |= {name: _rows(name, dict(extra, dependency_carry_speed=1.0), SEEDS) for name, extra in NO_HANDICAP.items()}
    report = {"handicap": chosen}
    for name in ARMS:
        if name != "reference":
            report[name] = pair_report(rows["reference"], rows[name], np.random.default_rng(0))
            report[name]["give"]["outcomes"] = outcomes(rows[name])
    report["reference_outcomes"] = outcomes(rows["reference"])
    report["no_handicap"] = pair_report(rows["h100_reference"], rows["h100_father"], np.random.default_rng(0))
    report["tested"] = TESTED
    report["screen_passed"] = report[TESTED]["verdict"]["passed"]
    (RESULTS / "fathers_screen.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


DIRECT_HANDICAP = 0.85  # section 12: the milder of the pilot's two handicaps


def lasting(reference, give, rng):
    """Episodes in which both species last, giving arm against the
    reference, paired by seed: the 95% bootstrap interval of the difference
    in the share of such episodes."""
    a = np.array([row["outcome"] == "coexist" for row in reference], dtype=float)
    b = np.array([row["outcome"] == "coexist" for row in give], dtype=float)
    draws = rng.integers(len(a), size=(RESAMPLES, len(a)))
    low, high = np.percentile(b[draws].mean(axis=1) - a[draws].mean(axis=1), [2.5, 97.5])
    return {"reference": int(a.sum()), "give": int(b.sum()), "difference_ci95": [float(low), float(high)]}


def direct_report(rows, tested=TESTED):
    """The verdict of section 12 (and 13, with its own arms and tested arm)
    from the per-episode rows of the arms."""
    report = {"handicap": DIRECT_HANDICAP}
    for name in rows:
        if name != "reference":
            report[name] = pair_report(rows["reference"], rows[name], np.random.default_rng(0))
            del report[name]["verdict"]  # section 11's tests are not section 12's
            for flag in ("met", "at_least_20pct_up"):  # children are described here, not tested
                del report[name]["give"]["children"][flag]
            report[name]["give"]["outcomes"] = outcomes(rows[name])
            report[name]["lasting"] = lasting(rows["reference"], rows[name], np.random.default_rng(0))
    report["reference_outcomes"] = outcomes(rows["reference"])
    name, tested = tested, report[tested]
    report["verdict"] = {
        "D0_reference_not_viable": not viable(tested["reference"]),
        "D1_giving_viable": bool(viable(tested["give"])),
        "D2_more_lasting_episodes": bool(tested["lasting"]["difference_ci95"][0] > 0),
    }
    report["tested"] = name
    report["met"] = all(report["verdict"].values())
    return report


def direct():
    extra = {"dependency_carry_speed": DIRECT_HANDICAP}
    rows = {name: _rows(f"direct_{name}", dict(arm, **extra), SEEDS) for name, arm in ARMS.items()}
    report = direct_report(rows)
    (RESULTS / "fathers_direct.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


# Section 13: the father carries his surplus to the mother and gives within
# 100 units. The other arms are section 12's, run again in the same batch.
HOME_SEEDS = list(range(10000, 10200))
HOME_ARMS = {
    "reference": {},
    "home": dict(_RULE, predator_father_provisioning_range=100, predator_father_provisioning_carry=True),  # tested
    "father_local": ARMS["father_local"],
    "father": ARMS["father"],
}


def home():
    extra = {"dependency_carry_speed": DIRECT_HANDICAP}
    rows = {name: _rows(f"home_{name}", dict(arm, **extra), HOME_SEEDS) for name, arm in HOME_ARMS.items()}
    report = direct_report(rows, "home")
    (RESULTS / "fathers_home.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    {"pilot": pilot, "main": main, "direct": direct, "home": home}[sys.argv[1]]()
