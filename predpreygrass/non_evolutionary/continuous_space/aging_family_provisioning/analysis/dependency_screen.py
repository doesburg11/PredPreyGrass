"""Rung 1, dependent children (RESULTS.md, section 4): the pilot's choice of
a grid cell and the confirm run's verdict, from summaries written by
measure_lifespans.py.

    python -m predpreygrass.non_evolutionary.continuous_space.aging_family_provisioning.analysis.dependency_screen pilot
    python -m predpreygrass.non_evolutionary.continuous_space.aging_family_provisioning.analysis.dependency_screen confirm
"""

import json
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np

RESULTS = Path(__file__).resolve().parent / "results"
PILOT_SEEDS = list(range(1000, 1050))
CONFIRM_SEEDS = list(range(200))
RESAMPLES = 10_000
TARGET_DIED_SHARE = Fraction(2, 5)


def load(name, settings, overrides, seeds):
    """The summary's per-episode rows, after checking that it is the
    registered sample: settings, checkpoint BE-01 and seeds."""
    from predpreygrass.non_evolutionary.continuous_space.aging_family_provisioning.measure_lifespans import BE01

    summary = json.loads((RESULTS / f"{name}.json").read_text())
    if summary["settings"] != settings or summary["overrides"] != overrides:
        raise ValueError(f"{name}: not made with the registered settings")
    if summary["checkpoint"] != str(BE01):
        raise ValueError(f"{name}: not made with checkpoint BE-01")
    if [row["seed"] for row in summary["per_episode"]] != seeds:
        raise ValueError(f"{name}: not the registered seeds")
    return summary["per_episode"]


def counts(rows):
    cohort = {fate: sum(row["children"]["cohort"][fate] for row in rows) for fate in ("independent", "hungry", "orphaned")}
    died = cohort["hungry"] + cohort["orphaned"]
    resolved = died + cohort["independent"]
    steps = sum(row["mature_without_children"][0] for row in rows)
    satiated = sum(row["mature_without_children"][1] for row in rows)
    return {
        "episodes": len(rows),
        "coexist": sum(row["outcome"] == "coexist" for row in rows),
        "cohort": cohort,
        "cohort_resolved": resolved,
        "cohort_died": died,
        "cohort_died_share": died / resolved if resolved else None,
        "independent_all": sum(row["children"]["all"]["independent"] for row in rows),
        "births": sum(row["predator_births"] for row in rows),
        "mature_without_children_steps": steps,
        "mature_without_children_satiated": satiated,
        "mature_without_children_satiated_share": satiated / steps if steps else None,
        "mean_predators": sum(row["predator_steps"] for row in rows) / sum(row["physics_steps"] for row in rows),
        "mean_prey": sum(row["prey_steps"] for row in rows) / sum(row["physics_steps"] for row in rows),
    }


def viable(c):
    """Both species last in at least three quarters of the episodes."""
    return 4 * c["coexist"] >= 3 * c["episodes"]


def shortage(c):
    """Of the cohort's children with a known fate, 20% to 80% died."""
    return c["cohort_resolved"] > 0 and c["cohort_resolved"] <= 5 * c["cohort_died"] <= 4 * c["cohort_resolved"]


def spare(c):
    """Mature predators without children are satiated in at least 10% of
    their physics steps."""
    return c["mature_without_children_steps"] > 0 and 10 * c["mature_without_children_satiated"] >= c["mature_without_children_steps"]


def cell_passes(c):
    """The pilot's conditions: viable, shortage, and at least 5 children
    with a known fate per episode."""
    return viable(c) and shortage(c) and c["cohort_resolved"] >= 5 * c["episodes"]


def choose(cells):
    """The passing cell whose share of children that died is nearest to
    TARGET_DIED_SHARE; the first in the grid's order on a tie. None if no
    cell passes."""
    passing = [name for name, c in cells.items() if cell_passes(c)]
    if not passing:
        return None
    # Exact fractions, so that a tie is a tie.
    return min(
        passing,
        key=lambda name: abs(Fraction(cells[name]["cohort_died"], cells[name]["cohort_resolved"]) - TARGET_DIED_SHARE),
    )


def more_children(main, subsidy, rng, level=95.0):
    """H3: children reaching independence, subsidy arm against main arm,
    paired by seed. level: of the bootstrap interval, in percent."""
    a = np.array([row["children"]["all"]["independent"] for row in main], dtype=float)
    b = np.array([row["children"]["all"]["independent"] for row in subsidy], dtype=float)
    draws = rng.integers(len(a), size=(RESAMPLES, len(a)))
    differences = b[draws].mean(axis=1) - a[draws].mean(axis=1)
    low, high = np.percentile(differences, [(100 - level) / 2, 100 - (100 - level) / 2])
    gate = a.sum() > 0 and 10 * int(b.sum()) >= 11 * int(a.sum())
    return {
        "main_per_episode": float(a.mean()),
        "subsidy_per_episode": float(b.mean()),
        "relative_gain": float(b.sum() / a.sum() - 1) if a.sum() else None,
        "at_least_10pct_up": bool(gate),
        "difference_ci95": [float(low), float(high)],  # at interval_level, 95% unless stated
        "interval_level": level,
        "met": bool(gate and low > 0),
    }


def pilot_report():
    """The six cells' counts and the choice, from the pilot's summaries."""
    from predpreygrass.non_evolutionary.continuous_space.aging_family_provisioning.config.config_env import DEPENDENTS_GRID

    cells = {name: counts(load(f"pilot_{name}", "DEPENDENTS", overrides, PILOT_SEEDS)) for name, overrides in DEPENDENTS_GRID.items()}
    return {"cells": cells, "passes": {name: cell_passes(c) for name, c in cells.items()}, "chosen": choose(cells)}


def pilot():
    report = pilot_report()
    (RESULTS / "dependency_pilot.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


def confirm():
    from predpreygrass.non_evolutionary.continuous_space.aging_family_provisioning.config import config_env

    chosen = pilot_report()["chosen"]  # worked out again from the pilot's summaries
    if chosen is None or config_env.DEPENDENTS_MAIN != config_env.DEPENDENTS_GRID[chosen]:
        raise ValueError("DEPENDENTS_MAIN is not the cell the pilot chose")
    cost = config_env.DEPENDENTS_MAIN["dependency_cost"]
    if config_env.DEPENDENTS_SUBSIDY != dict(config_env.DEPENDENTS_MAIN, dependency_subsidy=cost):
        raise ValueError("DEPENDENTS_SUBSIDY is not the main arm plus one child's cost")
    main = load("dependents_main", "DEPENDENTS_MAIN", config_env.DEPENDENTS_MAIN, CONFIRM_SEEDS)
    subsidy = load("dependents_subsidy", "DEPENDENTS_SUBSIDY", config_env.DEPENDENTS_SUBSIDY, CONFIRM_SEEDS)
    c = counts(main)
    h3 = more_children(main, subsidy, np.random.default_rng(0))
    verdict = {"H1_viable": viable(c), "H2_shortage": shortage(c), "H3_food_becomes_children": h3["met"], "H4_spare": spare(c)}
    verdict["rung_met"] = all(verdict.values())
    report = {"cell": chosen, "main": c, "subsidy": counts(subsidy), "H3": h3, "verdict": verdict}
    (RESULTS / "dependency_screen.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    {"pilot": pilot, "confirm": confirm}[sys.argv[1]]()
