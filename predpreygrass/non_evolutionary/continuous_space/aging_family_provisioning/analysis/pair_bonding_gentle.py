"""Pair bonding, step 5 (RESULTS.md, section 22): does a staying male recover
when the way back costs him less? Three arms on the same seeds: R (section
18's rule), H (staying at half speed), F (staying without the movement cost).

    python -m predpreygrass.non_evolutionary.continuous_space.aging_family_provisioning.analysis.pair_bonding_gentle interim
    python -m predpreygrass.non_evolutionary.continuous_space.aging_family_provisioning.analysis.pair_bonding_gentle

The summaries (per arm, two parts) are made by measure_lifespans.py with
--settings SEXES and one --set per key of ARMS[arm]. "interim" applies the
futility rule to the first part of all three arms. Without an argument the
script writes the counts per episode and arm (pair_bonding_gentle_table.json)
and the verdicts; with the table alone it recomputes them.

The tally, the checks of an episode's records and the ratios are section
18's (analysis/pair_bonding_stays.py).
"""

import json
import sys
from pathlib import Path

import numpy as np

from predpreygrass.non_evolutionary.continuous_space.aging_family_provisioning.analysis import pair_bonding_screen as screen
from predpreygrass.non_evolutionary.continuous_space.aging_family_provisioning.analysis import pair_bonding_stays as stays
from predpreygrass.non_evolutionary.continuous_space.aging_family_provisioning.analysis.dependency_screen import RESULTS
from predpreygrass.non_evolutionary.continuous_space.aging_family_provisioning.analysis.pair_bonding_mothers import resampled_sums

SEEDS = list(range(60000, 62000))
KINDS = stays.KINDS
SP, LP, SK, LK = KINDS
ARMS = {
    "R": dict(stays.EXTRA),
    "H": dict(stays.EXTRA, predator_male_stay_speed=0.5),
    "F": dict(stays.EXTRA, predator_male_stay_free=True),
}
MIN_EVENTS = 500  # T0: children that reach independence, per kind and arm
MIN_W = 1.20  # T1 (W_F), T2 (W_H)
MIN_S_H = 1.10  # T3
FUTILITY_BAR = 1.05
FIRST = 500  # seeds of the first part, all arms
COLUMNS = stays.COLUMNS
NAME = "pair_bonding_gentle"


def part_name(arm, part):
    return f"{NAME}_{arm}_part{part}"


def part_seeds(part):
    return SEEDS[:FIRST] if part == 1 else SEEDS[FIRST:]


def load(arm, part):
    """A summary's per-episode rows, after checking that it is the
    registered sample (the arm's settings, checkpoint BE-01, seeds) and that
    every episode's records fit together."""
    from predpreygrass.non_evolutionary.continuous_space.aging_family_provisioning.config.config_env import SEXES
    from predpreygrass.non_evolutionary.continuous_space.aging_family_provisioning.measure_lifespans import BE01

    name = part_name(arm, part)
    summary = json.loads((RESULTS / f"{name}.json").read_text())
    if summary["settings"] != "SEXES" or summary["overrides"] != dict(SEXES, **ARMS[arm]):
        raise ValueError(f"{name}: not made with the registered settings of arm {arm}")
    if Path(summary["checkpoint"]).parts[-2:] != BE01.parts[-2:]:
        raise ValueError(f"{name}: not made with checkpoint BE-01")
    if [row["seed"] for row in summary["per_episode"]] != part_seeds(part):
        raise ValueError(f"{name}: not the registered seeds")
    for row in summary["per_episode"]:
        check(row)
    return summary["per_episode"]


def check(row):
    """Section 18's checks, and the staying-cost records are of counted
    males of a staying kind."""
    stays.check(row)
    kinds = {male[0]: male[1] for male in row["males"]}
    if any(not str(kinds.get(agent, "")).startswith("staying") for agent in row["stay_cost"]):
        raise ValueError(f"seed {row['seed']}: staying-cost records of males that do not count or do not stay")


def paired_boot(tables):
    """Column sums of each resample, per arm, from one draw of seeds shared by
    all arms (the arms are joined by seed)."""
    arms = list(tables)
    joined = np.hstack([tables[arm] for arm in arms])
    boot = resampled_sums(joined)
    width = len(COLUMNS)
    return {arm: boot[:, i * width : (i + 1) * width] for i, arm in enumerate(arms)}


def s(sums):
    return stays.ratio(sums, SP, LP)


def w(top, bottom):
    """S in arm top over S in arm bottom; nan where either cannot be
    computed or the bottom is 0."""
    return stays.quotient(s(top), s(bottom))


def value(x):
    x = float(x)
    return None if np.isnan(x) else x


def futility(tables):
    """W_F and W_H on the first FIRST seeds; stop iff both are below the bar
    or cannot be computed."""
    sums = {arm: data[:FIRST].sum(axis=0) for arm, data in tables.items()}
    wf, wh = value(w(sums["F"], sums["R"])), value(w(sums["H"], sums["R"]))
    kill = (wf is None or wf < FUTILITY_BAR) and (wh is None or wh < FUTILITY_BAR)
    return {"episodes": FIRST, "W_F": wf, "W_H": wh, "bar": FUTILITY_BAR, "kill": kill}


def interim():
    tables = {arm: stays.table(load(arm, 1)) for arm in ARMS}
    out = futility(tables)
    (RESULTS / f"{NAME}_interim.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))
    return out


def _test(v, interval, bar):
    if v is None or interval is None:
        return "not answered"
    return "met" if v >= bar and interval[0] > 1 else "not met"


def verdict(tables, boot):
    """T0 to T3, each with its own verdict, as registered."""
    sums = {arm: data.sum(axis=0) for arm, data in tables.items()}
    events = {arm: {kind: int(stays.col(sums[arm], f"C_{kind}")) for kind in KINDS} for arm in ARMS}
    t0 = all(count >= MIN_EVENTS for arm in ARMS for count in events[arm].values())
    measures = {
        "W_F": (w(sums["F"], sums["R"]), w(boot["F"], boot["R"])),
        "W_H": (w(sums["H"], sums["R"]), w(boot["H"], boot["R"])),
        "S_H": (s(sums["H"]), s(boot["H"])),
    }
    est = {name: {"value": value(v), "interval": screen.interval(b)} for name, (v, b) in measures.items()}
    out = {"events": events, "T0": t0, **est}
    for test, name, bar in (("T1", "W_F", MIN_W), ("T2", "W_H", MIN_W), ("T3", "S_H", MIN_S_H)):
        out[test] = _test(est[name]["value"], est[name]["interval"], bar) if t0 else "not answered"
    return out


def reported(tables, boot):
    """Reported and not tested: S, K, G, B per arm; C/M per kind per arm and
    its ratio to arm R; G in arms F and H over G in arm R."""
    out = {}
    sums = {arm: data.sum(axis=0) for arm, data in tables.items()}
    for arm in ARMS:
        out[arm] = {
            name: {"value": value(m(sums[arm])), "interval": screen.interval(m(boot[arm]))}
            for name, m in stays.MEASURES.items()
        }
        out[arm]["children_per_male"] = {}
        for kind in KINDS:
            c, m = stays.col(sums[arm], f"C_{kind}"), stays.col(sums[arm], f"M_{kind}")
            out[arm]["children_per_male"][kind] = float(c / m) if m else None
    for arm in ("H", "F"):
        out[arm]["children_per_male_over_R"] = {
            kind: (out[arm]["children_per_male"][kind] / out["R"]["children_per_male"][kind])
            if out[arm]["children_per_male"][kind] is not None and out["R"]["children_per_male"][kind]
            else None
            for kind in KINDS
        }
        g = stays.quotient(stays.ratio(sums[arm], SP, SK), stays.ratio(sums["R"], SP, SK))
        gb = stays.quotient(stays.ratio(boot[arm], SP, SK), stays.ratio(boot["R"], SP, SK))
        out[arm]["G_over_G_R"] = {"value": value(g), "interval": screen.interval(gb)}
    return out


def staying(rows):
    """Per staying kind: staying steps per male, the share of his steps with
    a living dependent child in which he was farther than the range, and the
    movement energy he paid in staying steps, per male and per staying step."""
    out = {}
    for kind in (SP, SK):
        ids = [(r, m[0]) for r in rows for m in r["males"] if m[1] == kind]
        steps = sum(r["stay_cost"].get(agent, [0, 0.0])[0] for r, agent in ids)
        paid = sum(r["stay_cost"].get(agent, [0, 0.0])[1] for r, agent in ids)
        with_child = sum(r["stay"].get(agent, [0, 0])[0] for r, agent in ids)
        far = sum(r["stay"].get(agent, [0, 0])[1] for r, agent in ids)
        n = len(ids)
        out[kind] = {
            "males": n,
            "staying_steps_per_male": steps / n if n else None,
            "share_of_steps_with_a_child_farther_than_the_range": far / with_child if with_child else None,
            "movement_energy_paid_in_staying_steps_per_male": paid / n if n else None,
            "movement_energy_per_staying_step": paid / steps if steps else None,
        }
    return out


def report(tables, rows=None):
    boot = paired_boot(tables)
    out = verdict(tables, boot)
    out["reported"] = reported(tables, boot)
    if rows is not None:
        for arm in ARMS:
            out["reported"][arm]["description"] = stays.describe(rows[arm])
            out["reported"][arm]["staying"] = staying(rows[arm])
    return out


def stopped(first):
    """No verdicts: stopped by the futility rule, or no valid check."""
    if first is not None and first.get("kill") is True and first.get("bar") == FUTILITY_BAR and first.get("episodes") == FIRST:
        early = "stopped early; not evaluated"
        return {"T1": early, "T2": early, "T3": early, "interim": first}
    note = "no futility check" if first is None else "invalid futility check"
    return {"T1": "not answered", "T2": "not answered", "T3": "not answered", "note": note, "interim": first}


def main():
    path = RESULTS / f"{NAME}_table.json"
    out_path = RESULTS / f"{NAME}_screen.json"
    # The futility rule comes first: without its go-ahead there is no T0 to T3.
    check_file = RESULTS / f"{NAME}_interim.json"
    first = json.loads(check_file.read_text()) if check_file.exists() else None
    ok = first is not None and first.get("kill") is False and first.get("bar") == FUTILITY_BAR and first.get("episodes") == FIRST
    if not ok:
        out = stopped(first)
        out_path.write_text(json.dumps(out, indent=2) + "\n")
        print(json.dumps(out, indent=2))
        return out
    rows = None
    if all((RESULTS / f"{part_name(arm, part)}.json").exists() for arm in ARMS for part in (1, 2)):
        rows = {arm: load(arm, 1) + load(arm, 2) for arm in ARMS}
        stored = {"seeds": SEEDS, "columns": COLUMNS, "arms": {arm: stays.table(rows[arm]).astype(int).tolist() for arm in ARMS}}
        for arm in ARMS:
            if [row["seed"] for row in rows[arm]] != SEEDS:
                raise ValueError(f"arm {arm}: not the registered seeds")
        path.write_text(json.dumps(stored) + "\n")
    stored = json.loads(path.read_text())
    if (
        stored["columns"] != COLUMNS
        or stored["seeds"] != SEEDS
        or set(stored["arms"]) != set(ARMS)
        or any(len(stored["arms"][arm]) != len(SEEDS) for arm in ARMS)
    ):
        raise ValueError("not the registered table")
    tables = {arm: np.array(stored["arms"][arm], dtype=float) for arm in ARMS}
    # On every path: the go-ahead must be the futility rule's decision on the
    # table's own first part.
    again = futility(tables)
    if again["kill"] or again["W_F"] != first.get("W_F") or again["W_H"] != first.get("W_H"):
        raise ValueError("the futility check does not match the registered first part")
    out = report(tables, rows)
    out["interim"] = first
    out_path.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))
    return out


if __name__ == "__main__":
    interim() if sys.argv[1:] == ["interim"] else main()
