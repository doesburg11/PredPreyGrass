"""Pair bonding, step 2 (RESULTS.md, section 15): with providers and
keepers among the males, do providers father more children that grow up,
and is their lead larger when the male who last fed a mother fathers her
next child?

    python -m predpreygrass.non_evolutionary.continuous_space.aging_family_provisioning.analysis.pair_bonding_screen

Summaries are made by measure_lifespans.py with --settings SEXES and one
--set per key of EXTRA and of the arm (ARMS); see RESULTS.md, 15.1.
"""

import json

import numpy as np

from predpreygrass.non_evolutionary.continuous_space.aging_family_provisioning.analysis.dependency_screen import RESAMPLES, RESULTS, load

SEEDS = list(range(20000, 20300))
KINDS = ("provider", "keeper")
# Section 13's world and rule ("brings it home"), with two kinds of male.
EXTRA = {
    "dependency_carry_speed": 0.85,
    "predator_father_provisioning": "father",
    "predator_father_provisioning_keep": 12.0,
    "predator_father_provisioning_range": 100,
    "predator_father_provisioning_carry": True,
    "predator_male_kinds": True,
}
ARMS = {"nearest": {"predator_father_choice": "nearest"}, "returns": {"predator_father_choice": "last_giver"}}
MIN_CHILDREN = 100  # P0, per kind and arm
MIN_LEAD = 1.20  # P1


def _rows(arm):
    from predpreygrass.non_evolutionary.continuous_space.aging_family_provisioning.config.config_env import SEXES

    rows = load(f"pair_bonding_{arm}", "SEXES", dict(SEXES, **EXTRA, **ARMS[arm]), SEEDS)
    for row in rows:
        check(row)
    return rows


def check(row):
    """The records of one episode fit together: one conception per mother
    and step, every father a counted male with a kind, and the fates of the
    conceptions are those of the episode's children."""
    keys = [(c[0], c[1]) for c in row["conceptions"]]
    kinds = {male[0]: male[1] for male in row["males"]}
    fates = {fate: sum(c[7] == fate for c in row["conceptions"]) for fate in row["children"]["all"]}
    if len(set(keys)) != len(keys) or len(kinds) != len(row["males"]):
        raise ValueError(f"seed {row['seed']}: a conception or a male is recorded twice")
    if any(kinds.get(c[2]) not in KINDS or c[3] != kinds[c[2]] for c in row["conceptions"]):
        raise ValueError(f"seed {row['seed']}: a father is not a counted male of the recorded kind")
    if fates != row["children"]["all"] or len(keys) != row["predator_births"]:
        raise ValueError(f"seed {row['seed']}: conceptions and children's fates do not match")


def tally(row, founders=None):
    """One episode's counts per kind: [C, M, E]. M: the males of that kind
    that could be a father at some step (founders: only founders, True, or only later-born males, False); C: their
    children that reached independence; E: their steps as a possible
    father."""
    out = {kind: [0, 0, 0] for kind in KINDS}
    counted = {}
    for agent, kind, _, steps, founder, _ in row["males"]:
        if founders is None or founder == founders:
            counted[agent] = kind
            out[kind][1] += 1
            out[kind][2] += steps
    for conception in row["conceptions"]:
        father, fate = conception[2], conception[7]
        if fate == "independent" and father in counted:
            out[counted[father]][0] += 1
    return out


def table(rows, founders=None):
    """Episodes x (C provider, M provider, E provider, C keeper, M keeper,
    E keeper)."""
    return np.array([[v for kind in KINDS for v in tally(row, founders)[kind]] for row in rows], dtype=float)


def lead(sums, per=1):
    """R from summed counts (..., 6): providers' children per male (per=1)
    or per step as a possible father (per=2) over keepers'. nan where it
    cannot be computed (no males of a kind, or no children of keepers)."""
    sums = np.asarray(sums, dtype=float)
    cp, dp, ck, dk = sums[..., 0], sums[..., per], sums[..., 3], sums[..., 3 + per]
    ok = (dp > 0) & (dk > 0) & (ck > 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(ok, (cp / dp) / (ck / dk), np.nan)


def gain(returns, nearest):
    """Q = R returns / R nearest; nan where either R is nan or R nearest is 0."""
    returns, nearest = np.asarray(returns, dtype=float), np.asarray(nearest, dtype=float)
    ok = ~np.isnan(returns) & ~np.isnan(nearest) & (nearest > 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(ok, returns / nearest, np.nan)


def draws(episodes, resamples=RESAMPLES, seed=0):
    """The resamples' episode indices: the same for both arms."""
    return np.random.default_rng(seed).integers(0, episodes, (resamples, episodes))


def interval(values):
    """The 95% percentile interval, or None when any resample is nan (no
    resample is dropped)."""
    if np.isnan(values).any():
        return None
    return [float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))]


def estimate(tables, index, per=1):
    """R per arm and Q with intervals, from the arms' tables."""
    out = {}
    boot = {}
    for arm, data in tables.items():
        value = float(lead(data.sum(axis=0), per))
        boot[arm] = lead(data[index].sum(axis=1), per)
        out[f"R_{arm}"] = {"value": None if np.isnan(value) else value, "interval": interval(boot[arm])}
    value = float(gain(lead(tables["returns"].sum(axis=0), per), lead(tables["nearest"].sum(axis=0), per)))
    out["Q"] = {"value": None if np.isnan(value) else value, "interval": interval(gain(boot["returns"], boot["nearest"]))}
    return out


def verdict(tables, index):
    """P0 to P2 and the verdict, as registered."""
    est = estimate(tables, index)
    children = {arm: {"provider": int(data[:, 0].sum()), "keeper": int(data[:, 3].sum())} for arm, data in tables.items()}
    p0 = all(count >= MIN_CHILDREN for arm in children.values() for count in arm.values())
    r, q = est["R_returns"], est["Q"]
    p1 = None if r["value"] is None or r["interval"] is None else bool(r["value"] >= MIN_LEAD and r["interval"][0] > 1)
    p2 = None if q["value"] is None or q["interval"] is None else bool(q["interval"][0] > 1)
    if not p0 or p1 is None or p2 is None:
        result = "not answered"
    elif p1 and p2:
        result = "passed"
    else:
        result = "not passed"
    out = {"children_independent": children, "P0": p0, "P1": p1, "P2": p2, "verdict": result, **est}
    if result == "not passed" and p1:
        out["reading"] = "providers lead under the returns rule; an added lead over the nearest rule was not established"
    return out


def describe(rows):
    """Reported and not tested: one arm."""
    out = {"episodes": len(rows), "coexist": sum(row["outcome"] == "coexist" for row in rows)}
    conceptions = [(row["seed"], c) for row in rows for c in row["conceptions"]]
    kind_of = {(row["seed"], male[0]): male[1] for row in rows for male in row["males"]}
    out["conceptions"] = len(conceptions)
    out["independent_per_episode"] = sum(c[7] == "independent" for _, c in conceptions) / len(rows)
    out["energy_handed_over_per_episode"] = sum(row["energy_handed_over"] for row in rows) / len(rows)
    out["energy_received_per_episode"] = sum(row["energy_received"] for row in rows) / len(rows)
    out["father_is_remembered_male_share"] = sum(c[4] for _, c in conceptions) / len(conceptions) if conceptions else None
    out["father_is_not_nearest_share"] = sum(c[2] != c[5] for _, c in conceptions) / len(conceptions) if conceptions else None
    later = same = 0
    for row in rows:
        previous = {}
        for c in sorted(row["conceptions"], key=lambda c: c[1]):
            if c[0] in previous:
                later += 1
                same += previous[c[0]] == c[2]
            previous[c[0]] = c[2]
    out["later_children"] = later
    out["later_children_same_father_share"] = same / later if later else None
    for kind in KINDS:
        males = [male for row in rows for male in row["males"] if male[1] == kind]
        mine = [(seed, c) for seed, c in conceptions if kind_of[(seed, c[2])] == kind]
        grown = [(seed, c) for seed, c in mine if c[7] == "independent"]
        per_episode, per_father = {}, {}
        for seed, c in grown:
            per_episode[seed] = per_episode.get(seed, 0) + 1
            per_father[(seed, c[2])] = per_father.get((seed, c[2]), 0) + 1
        dead = [male[5] for male in males if male[5] is not None]
        out[kind] = {
            "males": len(males),
            "founders": sum(male[4] for male in males),
            "steps_as_possible_father_per_male": sum(male[3] for male in males) / len(males) if males else None,
            "died": len(dead),
            "mean_age_at_death_of_the_dead": sum(dead) / len(dead) if dead else None,
            "conceptions": len(mine),
            "conceptions_per_male": len(mine) / len(males) if males else None,
            "children": {fate: sum(c[7] == fate for _, c in mine) for fate in ("independent", "hungry", "orphaned", "unresolved")},
            "episodes_with_independent_children": len(per_episode),
            "largest_share_from_one_episode": max(per_episode.values()) / len(grown) if grown else None,
            "largest_share_from_one_father": max(per_father.values()) / len(grown) if grown else None,
        }
    return out


def report(rows):
    index = draws(len(SEEDS))
    tables = {arm: table(rows[arm]) for arm in ARMS}
    out = verdict(tables, index)
    out["reported"] = {
        "founders": estimate({arm: table(rows[arm], True) for arm in ARMS}, index),
        "later_born": estimate({arm: table(rows[arm], False) for arm in ARMS}, index),
        "per_step_as_possible_father": estimate(tables, index, per=2),
        "arms": {arm: describe(rows[arm]) for arm in ARMS},
    }
    return out


def main():
    out = report({arm: _rows(arm) for arm in ARMS})
    (RESULTS / "pair_bonding_screen.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
