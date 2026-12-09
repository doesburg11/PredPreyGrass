"""Pair bonding, step 4 (RESULTS.md, section 18): with males that stay or
leave and give or keep, and the nearest fertile male as father, does a male
that stays near the mother of his dependent child father her next child
more often, and does it pay him?

    python -m predpreygrass.non_evolutionary.continuous_space.aging_family_provisioning.analysis.pair_bonding_stays interim
    python -m predpreygrass.non_evolutionary.continuous_space.aging_family_provisioning.analysis.pair_bonding_stays

The summaries (two parts, PARTS) are made by measure_lifespans.py with
--settings SEXES and one --set per key of EXTRA (RESULTS.md, 18.1).
"interim" applies the futility rule to the first part. Without an argument
the script writes the counts per episode (pair_bonding_stays_table.json)
and the verdict; with the table alone it recomputes the verdict.

Conception rows (measure_lifespans.py): 0 mother, 1 step, 2 father,
3 father's kind, 4 named by memory, 5 nearest fertile male, 6 child's sex,
7 fate, 8 mother's kind, 9 and 10 her remembered male, 11 the carrier of the
father's youngest dependent child before the conception, 12 her distance to
the father, 13 the father of her conception before, 14 he could father now,
15 she carries a dependent child of his, 16 she carries his youngest.
"""

import json
import sys
from pathlib import Path

import numpy as np

from predpreygrass.non_evolutionary.continuous_space.aging_family_provisioning.analysis import pair_bonding_screen as screen
from predpreygrass.non_evolutionary.continuous_space.aging_family_provisioning.analysis.dependency_screen import RESULTS
from predpreygrass.non_evolutionary.continuous_space.aging_family_provisioning.analysis.pair_bonding_mothers import resampled_sums

SEEDS = list(range(50000, 54000))
KINDS = ("staying_provider", "leaving_provider", "staying_keeper", "leaving_keeper")
SP, LP, SK, LK = KINDS
STAY_RANGE = 100
EXTRA = dict(screen.EXTRA, predator_male_stay_range=STAY_RANGE)
MIN_EVENTS = 1000  # T0
MIN_B = 0.10  # T1
MIN_S = 1.10  # T2
MIN_KG = 1.20  # T3
# Columns of the table, per episode and kind of male. C: his children that
# reached independence; M: males that count; E: their steps as a possible
# father; L: second and later conceptions of a mother whose conception
# before had a father of this kind; R: those of L with the same father again.
COLUMNS = [f"{x}_{kind}" for kind in KINDS for x in "CMELR"]
# The run is played in two parts; the futility rule is applied after the first.
PARTS = {"pair_bonding_stays_part1": SEEDS[:500], "pair_bonding_stays_part2": SEEDS[500:]}
MIN_INTERIM_B = 0.05


def load(name, seeds):
    """A summary's per-episode rows, after checking that it is the
    registered sample (settings, checkpoint BE-01, seeds) and that every
    episode's records fit together."""
    from predpreygrass.non_evolutionary.continuous_space.aging_family_provisioning.config.config_env import SEXES
    from predpreygrass.non_evolutionary.continuous_space.aging_family_provisioning.measure_lifespans import BE01

    summary = json.loads((RESULTS / f"{name}.json").read_text())
    if summary["settings"] != "SEXES" or summary["overrides"] != dict(SEXES, **EXTRA):
        raise ValueError(f"{name}: not made with the registered settings")
    if Path(summary["checkpoint"]).parts[-2:] != BE01.parts[-2:]:
        raise ValueError(f"{name}: not made with checkpoint BE-01")
    if [row["seed"] for row in summary["per_episode"]] != seeds:
        raise ValueError(f"{name}: not the registered seeds")
    for row in summary["per_episode"]:
        check(row)
    return summary["per_episode"]


def check(row):
    """The records of one episode fit together: one conception per mother
    and step, every father a counted male of the recorded kind and the
    nearest fertile male, the fates are those of the episode's children,
    every conception names the father of the mother's conception before,
    and the staying and energy records are of counted males."""
    seed = row["seed"]
    keys = [(c[0], c[1]) for c in row["conceptions"]]
    kinds = {male[0]: male[1] for male in row["males"]}
    if len(set(keys)) != len(keys) or len(kinds) != len(row["males"]):
        raise ValueError(f"seed {seed}: a conception or a male is recorded twice")
    if any(kind not in KINDS for kind in kinds.values()):
        raise ValueError(f"seed {seed}: a male of an unknown kind")
    if any(kinds.get(c[2]) != c[3] for c in row["conceptions"]):
        raise ValueError(f"seed {seed}: a father is not a counted male of the recorded kind")
    if any(c[2] != c[5] or c[4] for c in row["conceptions"]):
        raise ValueError(f"seed {seed}: a father is not the nearest fertile male")
    fates = {fate: sum(c[7] == fate for c in row["conceptions"]) for fate in row["children"]["all"]}
    if fates != row["children"]["all"] or len(keys) != row["predator_births"]:
        raise ValueError(f"seed {seed}: conceptions and children's fates do not match")
    before = {}
    for c in sorted(row["conceptions"], key=lambda c: c[1]):
        if c[13] != before.get(c[0]):
            raise ValueError(f"seed {seed}: a conception does not name the father of the one before")
        before[c[0]] = c[2]
    if set(row["male_energy"]) != set(kinds) or not set(row["stay"]) <= set(kinds):
        raise ValueError(f"seed {seed}: energy or staying records of males that do not count")


def tally(row, founders=None):
    """One episode's counts, in the order of COLUMNS. founders: only
    founding males (True) or only later-born ones (False); L and R then
    count the conceptions whose earlier father is such a male."""
    out = dict.fromkeys(COLUMNS, 0)
    counted = {}
    for agent, kind, _, steps, founder, _ in row["males"]:
        if founders is None or founder == founders:
            counted[agent] = kind
            out[f"M_{kind}"] += 1
            out[f"E_{kind}"] += steps
    before = {}
    for c in sorted(row["conceptions"], key=lambda c: c[1]):
        if c[2] in counted and c[7] == "independent":
            out[f"C_{counted[c[2]]}"] += 1
        earlier = before.get(c[0])
        if earlier in counted:
            out[f"L_{counted[earlier]}"] += 1
            out[f"R_{counted[earlier]}"] += c[2] == earlier
        before[c[0]] = c[2]
    return [out[name] for name in COLUMNS]


def table(rows, founders=None):
    return np.array([tally(row, founders) for row in rows], dtype=float).reshape(len(rows), len(COLUMNS))


def col(sums, name):
    return np.asarray(sums, dtype=float)[..., COLUMNS.index(name)]


def ratio(sums, a, b, per="M"):
    """Children per male (per="E": per step as a possible father) of kind a
    over those of kind b; nan where it cannot be computed."""
    ca, da, cb, db = col(sums, f"C_{a}"), col(sums, f"{per}_{a}"), col(sums, f"C_{b}"), col(sums, f"{per}_{b}")
    ok = (da > 0) & (db > 0) & (cb > 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(ok, (ca / da) / (cb / db), np.nan)


def recurrence(sums, a, b):
    """The share of later conceptions with the same father again after a
    father of kind a, minus that after one of kind b; nan where either has
    none."""
    la, ra, lb, rb = col(sums, f"L_{a}"), col(sums, f"R_{a}"), col(sums, f"L_{b}"), col(sums, f"R_{b}")
    ok = (la > 0) & (lb > 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(ok, ra / la - rb / lb, np.nan)


def quotient(top, bottom):
    top, bottom = np.asarray(top, dtype=float), np.asarray(bottom, dtype=float)
    ok = ~np.isnan(top) & ~np.isnan(bottom) & (bottom > 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(ok, top / bottom, np.nan)


MEASURES = {
    "S": lambda s: ratio(s, SP, LP),
    "K": lambda s: ratio(s, SP, LK),
    "G": lambda s: ratio(s, SP, SK),
    "B": lambda s: recurrence(s, SP, LP),
}
REPORTED = {
    "guarding_staying_keeper_over_leaving_keeper": lambda s: ratio(s, SK, LK),
    "S_over_guarding": lambda s: quotient(ratio(s, SP, LP), ratio(s, SK, LK)),
    "B_keepers": lambda s: recurrence(s, SK, LK),
    "leaving_provider_over_leaving_keeper": lambda s: ratio(s, LP, LK),
    "S_per_step": lambda s: ratio(s, SP, LP, "E"),
    "K_per_step": lambda s: ratio(s, SP, LK, "E"),
    "G_per_step": lambda s: ratio(s, SP, SK, "E"),
}


def value(measure, sums):
    out = float(measure(sums))
    return None if np.isnan(out) else out


def estimate(data, boot, measures=MEASURES):
    sums = data.sum(axis=0)
    return {name: {"value": value(m, sums), "interval": screen.interval(m(boot))} for name, m in measures.items()}


def interim():
    """The futility rule after the first part: stop when B is below
    MIN_INTERIM_B or cannot be computed."""
    name = next(iter(PARTS))
    data = table(load(name, PARTS[name]))
    b = value(MEASURES["B"], data.sum(axis=0))
    out = {"episodes": len(PARTS[name]), "B": b, "bar": MIN_INTERIM_B}
    out["counts"] = {n: int(v) for n, v in zip(COLUMNS, data.sum(axis=0)) if n[0] in "LR"}
    out["kill"] = b is None or b < MIN_INTERIM_B
    (RESULTS / "pair_bonding_stays_interim.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))
    return out


def verdict(data, boot):
    """T0 to T3 and the verdict, as registered."""
    est = estimate(data, boot)
    sums = data.sum(axis=0)
    events = {f"C_{kind}": int(col(sums, f"C_{kind}")) for kind in KINDS}
    events.update({f"L_{kind}": int(col(sums, f"L_{kind}")) for kind in (SP, LP)})
    t0 = all(count >= MIN_EVENTS for count in events.values())

    def holds(name, bar, above):
        v, interval = est[name]["value"], est[name]["interval"]
        if v is None or interval is None:
            return None
        return bool(v >= bar and interval[0] > above)

    t1, t2 = holds("B", MIN_B, 0), holds("S", MIN_S, 1)
    k, g = holds("K", MIN_KG, 1), holds("G", MIN_KG, 1)
    t3 = None if None in (k, g) else (k and g)
    if not t0 or None in (t1, t2, t3):
        result = "not answered"
    elif t1 and t2 and t3:
        result = "passed"
    else:
        result = "not passed"
    out = {"events": events, "T0": t0, "T1": t1, "T2": t2, "T3": t3, "T3_K": k, "T3_G": g, "verdict": result, **est}
    if result == "not passed":
        readings = []
        if t1 and not t2:
            readings.append("a staying provider fathers her next child more often; a gain in children that grow up was not established")
        if t2 and g is False:
            readings.append("staying paid; that giving adds to it was not established")
        if readings:
            out["reading"] = readings
    return out


def _mean(values):
    return sum(values) / len(values) if values else None


def _by_mother(conceptions):
    out = {}
    for seed, c in conceptions:
        out.setdefault((seed, c[0]), []).append(c)
    return out


def describe(rows):
    """Reported and not tested."""
    out = {"episodes": len(rows), "episodes_both_species_last": sum(r["outcome"] == "coexist" for r in rows)}
    conceptions = [(r["seed"], c) for r in rows for c in r["conceptions"]]
    out["independent_per_episode"] = sum(c[7] == "independent" for _, c in conceptions) / len(rows)
    per_kind = {}
    for kind in KINDS:
        males = [(r["seed"], m) for r in rows for m in r["males"] if m[1] == kind]
        ids = {(seed, m[0]) for seed, m in males}
        mine = [c for seed, c in conceptions if (seed, c[2]) in ids]
        known = [c for c in mine if c[7] != "unresolved"]
        steps = sum(m[3] for _, m in males)
        energy = [r["male_energy"][m[0]] for r in rows for m in r["males"] if m[1] == kind]
        stay = [r["stay"].get(m[0], [0, 0]) for r in rows for m in r["males"] if m[1] == kind]
        dead = [m[5] for _, m in males if m[5] is not None]
        with_child = sum(s[0] for s in stay)
        n = len(males)
        per_kind[kind] = {
            "males": n,
            "conceptions_per_male": len(mine) / n if n else None,
            "with_the_mother_he_stays_or_would_stay_with": sum(c[11] == c[0] for c in mine),
            "with_another_female_while_he_has_a_dependent_child": sum(c[11] is not None and c[11] != c[0] for c in mine),
            "without_a_dependent_child": sum(c[11] is None for c in mine),
            "independent_share_of_known_fates": sum(c[7] == "independent" for c in known) / len(known) if known else None,
            "unresolved": len(mine) - len(known),
            "steps_as_possible_father_per_male": steps / n if n else None,
            "energy_eaten_per_step_as_possible_father": sum(e[0] for e in energy) / steps if steps else None,
            "energy_handed_over_per_male": sum(e[1] for e in energy) / n if n else None,
            "energy_received_from_him_per_male": sum(e[2] for e in energy) / n if n else None,
            "died": len(dead),
            "mean_age_at_death": _mean(dead),
            "steps_with_a_dependent_child": with_child,
            "share_of_those_farther_than_the_range": sum(s[1] for s in stay) / with_child if with_child else None,
            "distance_to_the_mother_at_conception_mean": _mean([c[12] for c in mine]),
            "distance_to_the_mother_at_conception_median": float(np.median([c[12] for c in mine])) if mine else None,
            "independent_per_conception": sum(c[7] == "independent" for c in mine) / len(mine) if mine else None,
            # Per mother: her children by fathers of this kind that grew up
            # per conception by them, averaged over mothers (each mother of
            # an episode once).
            "per_mother_independent_per_conception": _mean(
                [
                    sum(c[7] == "independent" for c in group) / len(group)
                    for group in _by_mother([(seed, c) for seed, c in conceptions if (seed, c[2]) in ids]).values()
                ]
            ),
        }
    out["per_kind"] = per_kind
    later = [c for _, c in conceptions if c[13] is not None]
    out["later_conceptions"] = len(later)
    out["later_with_a_dependent_child_of_the_earlier_father"] = sum(c[15] for c in later) / len(later) if later else None
    kind_of = {(r["seed"], m[0]): m[1] for r in rows for m in r["males"]}
    split = {}
    for kind in (SP, LP, SK, LK):
        after = [c for seed, c in conceptions if c[13] is not None and kind_of.get((seed, c[13])) == kind]
        split[kind] = {}
        for label, index in (("could_father", 14), ("she_carries_his_child", 15), ("she_carries_his_youngest", 16)):
            for flag in (True, False):
                group = [c for c in after if bool(c[index]) is flag]
                split[kind][f"{label}_{str(flag).lower()}"] = {
                    "conceptions": len(group),
                    "same_father_share": sum(c[2] == c[13] for c in group) / len(group) if group else None,
                }
    out["recurrence_split"] = split
    return out


def report(data, rows=None):
    boot = resampled_sums(data)
    out = verdict(data, boot)
    out["reported"] = estimate(data, boot, REPORTED)
    if rows is not None:
        for name, founders in (("founders", True), ("later_born", False)):
            part = table(rows, founders)
            out["reported"][name] = estimate(part, resampled_sums(part), {k: MEASURES[k] for k in "SKB"})
        out["reported"]["description"] = describe(rows)
    return out


def main():
    path = RESULTS / "pair_bonding_stays_table.json"
    # The futility rule comes first: without its go-ahead there is no T0 to T3.
    check_file = RESULTS / "pair_bonding_stays_interim.json"
    first = json.loads(check_file.read_text()) if check_file.exists() else None
    ok = (
        first is not None
        and first.get("kill") is False
        and first.get("bar") == MIN_INTERIM_B
        and first.get("episodes") == len(PARTS["pair_bonding_stays_part1"])
    )
    if not ok:
        out = {"verdict": "stopped by the futility rule" if first else "not answered: no futility check", "interim": first}
        (RESULTS / "pair_bonding_stays_screen.json").write_text(json.dumps(out, indent=2) + "\n")
        print(json.dumps(out, indent=2))
        return out
    rows = None
    if all((RESULTS / f"{name}.json").exists() for name in PARTS):
        rows = [row for name, seeds in PARTS.items() for row in load(name, seeds)]
        data = table(rows)
        path.write_text(json.dumps({"seeds": [row["seed"] for row in rows], "columns": COLUMNS, "rows": data.astype(int).tolist()}) + "\n")
    stored = json.loads(path.read_text())
    if stored["columns"] != COLUMNS or stored["seeds"] != SEEDS or len(stored["rows"]) != len(SEEDS):
        raise ValueError("not the registered table")
    data = np.array(stored["rows"], dtype=float)
    # On every path: the go-ahead must be the futility rule's decision on
    # the table's own first part.
    b = value(MEASURES["B"], data[: len(PARTS["pair_bonding_stays_part1"])].sum(axis=0))
    if b is None or b != first.get("B") or b < MIN_INTERIM_B:
        raise ValueError("the futility check does not match the registered first part")
    out = report(data, rows)
    (RESULTS / "pair_bonding_stays_screen.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))
    return out


if __name__ == "__main__":
    interim() if sys.argv[1:] == ["interim"] else main()
