"""Pair bonding, step 3a (RESULTS.md, section 17): with returners and
non-returners among the females, and providers and keepers among the males,
does returning to a nearby provider pay a mother?

    python -m predpreygrass.non_evolutionary.continuous_space.aging_family_provisioning.analysis.pair_bonding_mothers interim
    python -m predpreygrass.non_evolutionary.continuous_space.aging_family_provisioning.analysis.pair_bonding_mothers

The summaries (two parts, PARTS) are made by measure_lifespans.py with
--settings SEXES and one --set per key of EXTRA (RESULTS.md, 17.1).
"interim" applies the futility rule to the first part. Without an argument
the script writes the counts per episode (pair_bonding_mothers_table.json)
and the verdict; with the table alone it recomputes the verdict.
"""

import sys

import json
from pathlib import Path

import numpy as np

from predpreygrass.non_evolutionary.continuous_space.aging_family_provisioning.analysis import pair_bonding_screen as screen
from predpreygrass.non_evolutionary.continuous_space.aging_family_provisioning.analysis.dependency_screen import RESAMPLES, RESULTS

SEEDS = list(range(30000, 36000))
FEMALES = ("returner", "non_returner")
EXTRA = dict(screen.EXTRA, predator_father_choice="last_giver", predator_father_choice_range=100, predator_female_kinds=True)
MIN_CHILDREN = 1000  # A0, per kind; and per kind of female in second and later conceptions
MIN_MOTHERS_LEAD = 1.02  # A2
MIN_LEAD = 1.20  # A3
# Columns of the table, per episode. C: children that reached independence;
# M: animals of the kind that count; E: their steps as a possible parent;
# L: second and later conceptions of mothers of the kind; P: those of L
# with a provider as father.
COLUMNS = [f"{x}_{kind}" for kind in FEMALES for x in "CMELP"] + [f"{x}_{kind}" for kind in screen.KINDS for x in "CME"]
CHUNK = 250
# The run is played in two parts; the futility rule (17.1) is applied after the first.
PARTS = {"pair_bonding_mothers_part1": SEEDS[:1000], "pair_bonding_mothers_part2": SEEDS[1000:]}
MIN_CHANGED_SHARE = 0.02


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
    """screen.check, and every mother is a counted female of the recorded kind."""
    screen.check(row)
    kinds = {female[0]: female[1] for female in row["females"]}
    if len(kinds) != len(row["females"]):
        raise ValueError(f"seed {row['seed']}: a female is recorded twice")
    if any(kinds.get(c[0]) not in FEMALES or c[8] != kinds[c[0]] for c in row["conceptions"]):
        raise ValueError(f"seed {row['seed']}: a mother is not a counted female of the recorded kind")


def changed_share(rows):
    """Of the returners' conceptions, the share in which the father is not
    the nearest fertile male (None without any)."""
    returners = [c for row in rows for c in row["conceptions"] if c[8] == "returner"]
    return sum(c[2] != c[5] for c in returners) / len(returners) if returners else None


def interim():
    """The futility rule after the first part: stop when the return rule
    changed the father in fewer than MIN_CHANGED_SHARE of the returners'
    conceptions."""
    name = next(iter(PARTS))
    share = changed_share(load(name, PARTS[name]))
    out = {"episodes": len(PARTS[name]), "returners_father_is_not_nearest_share": share, "bar": MIN_CHANGED_SHARE}
    out["kill"] = share is None or share < MIN_CHANGED_SHARE
    (RESULTS / "pair_bonding_mothers_interim.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))


def tally(row, founders=None):
    """One episode's counts, in the order of COLUMNS. founders: only
    founding females and males (True) or only later-born ones (False)."""
    out = dict.fromkeys(COLUMNS, 0)
    counted = {}
    for agent, kind, _, steps, founder in row["females"]:
        if founders is None or founder == founders:
            counted[agent] = kind
            out[f"M_{kind}"] += 1
            out[f"E_{kind}"] += steps
    mothers = set()
    for c in sorted(row["conceptions"], key=lambda c: c[1]):
        kind = counted.get(c[0])
        if kind is not None:
            out[f"C_{kind}"] += c[7] == "independent"
            if c[0] in mothers:
                out[f"L_{kind}"] += 1
                out[f"P_{kind}"] += c[3] == "provider"
        mothers.add(c[0])
    males = screen.tally(row, founders)
    for kind in screen.KINDS:
        out[f"C_{kind}"], out[f"M_{kind}"], out[f"E_{kind}"] = males[kind]
    return [out[name] for name in COLUMNS]


def table(rows, founders=None):
    return np.array([tally(row, founders) for row in rows], dtype=float)


def col(sums, name):
    return np.asarray(sums, dtype=float)[..., COLUMNS.index(name)]


def mothers_lead(sums, per="M"):
    """F: returners' children per returner over non-returners' (per="E":
    per step in which she could conceive). nan where it cannot be computed."""
    stacked = np.stack([col(sums, f"{x}_{kind}") for kind in FEMALES for x in ("C", per, per)], axis=-1)
    return screen.lead(stacked)


def provider_lead(sums):
    """R as in section 15."""
    stacked = np.stack([col(sums, f"{x}_{kind}") for kind in screen.KINDS for x in "CME"], axis=-1)
    return screen.lead(stacked)


def mechanism(sums):
    """D: the share of provider fathers among second and later conceptions,
    returners minus non-returners. nan where a kind has none."""
    lr, pr, ln, pn = (col(sums, f"{x}_{kind}") for kind in FEMALES for x in "LP")
    ok = (lr > 0) & (ln > 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(ok, pr / lr - pn / ln, np.nan)


def resampled_sums(data, resamples=RESAMPLES, seed=0):
    """The column sums of each resample of the episodes (drawn with
    replacement, all kinds together)."""
    rng = np.random.default_rng(seed)
    episodes = len(data)
    out = []
    for start in range(0, resamples, CHUNK):
        times = rng.multinomial(episodes, np.full(episodes, 1.0 / episodes), size=min(CHUNK, resamples - start))
        out.append(times @ data)
    return np.concatenate(out)


def estimate(data, boot):
    out = {}
    for name, measure in (("F", mothers_lead), ("R", provider_lead), ("D", mechanism)):
        value = float(measure(data.sum(axis=0)))
        out[name] = {"value": None if np.isnan(value) else value, "interval": screen.interval(measure(boot))}
    return out


def verdict(data, boot):
    """A0 to A3 and the verdict, as registered."""
    est = estimate(data, boot)
    sums = data.sum(axis=0)
    events = {name: int(col(sums, name)) for name in COLUMNS if name[0] in "CL"}
    a0 = all(count >= MIN_CHILDREN for count in events.values())

    def holds(measure, bar, above):
        value, interval = est[measure]["value"], est[measure]["interval"]
        if value is None or interval is None:
            return None
        return bool((bar is None or value >= bar) and interval[0] > above)

    a1, a2, a3 = holds("D", None, 0), holds("F", MIN_MOTHERS_LEAD, 1), holds("R", MIN_LEAD, 1)
    if not a0 or None in (a1, a2, a3):
        result = "not answered"
    elif a1 and a2 and a3:
        result = "passed"
    else:
        result = "not passed"
    out = {"events": events, "A0": a0, "A1": a1, "A2": a2, "A3": a3, "verdict": result, **est}
    if result == "not passed" and a1 and not a2:
        out["reading"] = "returners conceive more often with providers; a gain in children was not established"
    return out


def describe(rows):
    """Reported and not tested."""
    out = {}
    for name, founders in (("all", None), ("founders", True), ("later_born", False)):
        sums = dict(zip(COLUMNS, table(rows, founders).sum(axis=0)))
        out[name] = {}
        for kind in FEMALES:
            agents = {(row["seed"], f[0]) for row in rows for f in row["females"] if f[1] == kind and founders in (None, f[4])}
            mine = [c for row in rows for c in row["conceptions"] if (row["seed"], c[0]) in agents]
            out[name][kind] = {
                "females": int(sums[f"M_{kind}"]),
                "conceptions_per_female": len(mine) / len(agents) if agents else None,
                "independent_per_conception": sum(c[7] == "independent" for c in mine) / len(mine) if mine else None,
                "independent_per_female": sums[f"C_{kind}"] / len(agents) if agents else None,
                "steps_as_possible_mother_per_female": sums[f"E_{kind}"] / len(agents) if agents else None,
                "unresolved": sum(c[7] == "unresolved" for c in mine),
                "later_conceptions": int(sums[f"L_{kind}"]),
                "provider_share_of_later_conceptions": sums[f"P_{kind}"] / sums[f"L_{kind}"] if sums[f"L_{kind}"] else None,
                "provider_share_of_all_conceptions": sum(c[3] == "provider" for c in mine) / len(mine) if mine else None,
            }
    conceptions = [c for row in rows for c in row["conceptions"]]
    returners = [c for c in conceptions if c[8] == "returner"]
    out["returners_conceptions"] = len(returners)
    if not returners:
        return out
    out["returners_with_a_remembered_male_that_could_father"] = sum(bool(c[9]) for c in returners) / len(returners)
    out["of_those_farther_than_the_range"] = sum(bool(c[9]) and c[10] > EXTRA["predator_father_choice_range"] for c in returners) / max(
        1, sum(bool(c[9]) for c in returners)
    )
    out["returners_father_is_remembered_male_share"] = sum(c[4] for c in returners) / len(returners)
    out["returners_father_is_not_nearest_share"] = sum(c[2] != c[5] for c in returners) / len(returners)
    out["non_returners_father_is_not_nearest_share"] = sum(c[2] != c[5] for c in conceptions if c[8] != "returner") / max(
        1, len(conceptions) - len(returners)
    )
    return out


def report(data, rows=None):
    boot = resampled_sums(data)
    out = verdict(data, boot)
    out["reported"] = {
        "F_per_step_as_possible_mother": {
            "value": float(mothers_lead(data.sum(axis=0), "E")),
            "interval": screen.interval(mothers_lead(boot, "E")),
        }
    }
    if rows is not None:
        for name, founders in (("founders", True), ("later_born", False)):
            part = table(rows, founders)
            out["reported"][name] = estimate(part, resampled_sums(part))
        out["reported"]["mothers"] = describe(rows)
        out["reported"]["as_in_section_15"] = screen.describe(rows)
    return out


def main():
    path = RESULTS / "pair_bonding_mothers_table.json"
    # The futility rule comes first: without its go-ahead there is no A0 to A3.
    check_file = RESULTS / "pair_bonding_mothers_interim.json"
    first = json.loads(check_file.read_text()) if check_file.exists() else None
    if first is None or first["kill"] is not False or first["bar"] != MIN_CHANGED_SHARE:
        out = {"verdict": "stopped by the futility rule" if first else "not answered: no futility check", "interim": first}
        (RESULTS / "pair_bonding_mothers_screen.json").write_text(json.dumps(out, indent=2) + "\n")
        print(json.dumps(out, indent=2))
        return
    rows = None
    if all((RESULTS / f"{name}.json").exists() for name in PARTS):
        rows = [row for name, seeds in PARTS.items() for row in load(name, seeds)]
        data = table(rows)
        path.write_text(json.dumps({"seeds": [SEEDS[0], SEEDS[-1]], "columns": COLUMNS, "rows": data.astype(int).tolist()}) + "\n")
    stored = json.loads(path.read_text())
    if stored["columns"] != COLUMNS or stored["seeds"] != [SEEDS[0], SEEDS[-1]] or len(stored["rows"]) != len(SEEDS):
        raise ValueError("not the registered table")
    out = report(np.array(stored["rows"], dtype=float), rows)
    (RESULTS / "pair_bonding_mothers_screen.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    interim() if sys.argv[1:] == ["interim"] else main()
