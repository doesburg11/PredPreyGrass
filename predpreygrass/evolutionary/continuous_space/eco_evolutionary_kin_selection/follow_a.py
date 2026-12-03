"""Follow-up A (DESIGN.md, pre-registered 2026-12-03): can a family label make
helping pay in the continuous world? A theory screen on rung 0's records, no
new simulation.

The act: at each catch the catcher gives C energy and a family member alive at
that moment, drawn uniformly, gains k C. A family member is another hunter
with pedigree distance d <= FAMILY_D within the episode (relatedness.
pedigree_distance; founders have no recorded parents). Family members are
taken from the position snapshot at or just before the catch.

Per catch event with at least one family member: excess r = mean over the
members of z_c z_m + 1 / (n - 1), z the neutral gene standardised over the
snapshot's hunters plus the catcher (n of them), as rung 1. r_family: the mean
over those events, 95% bootstrap interval over episodes (2000 resamples, seed
0), r_low its lower end; k* = 1 / r_low, k_run = MARGIN k*.

Pass (all three, on the L arm):
- F0: at least MIN_FAMILY_SHARE of catch events have a family member alive;
- F1: k_run <= K_MAX;
- F2: (k_run - 1) C <= the median catcher gain over all catch events.
Rung 1's F3 is not checked (the records hold no energy for family members).

Also reported, not gated: r_family for d = 1, d = 2, d <= 4 and any pedigree
link; the share of events with a family member; mean family members per event.

    python -m predpreygrass.evolutionary.continuous_space.eco_evolutionary_kin_selection.follow_a OUT --from DIR [DIR ...]

reads DIR/records.jsonl and writes OUT/follow_a.json.
"""

import argparse
import json
import math
from pathlib import Path

import numpy as np

from predpreygrass.evolutionary.continuous_space.eco_evolutionary_kin_selection import relatedness
from predpreygrass.evolutionary.continuous_space.eco_evolutionary_kin_selection.rung1 import C, K_MAX, MARGIN

FAMILY_D = 4
MIN_FAMILY_SHARE = 0.25
CLASSES = {"d1": lambda d: d == 1, "d2": lambda d: d == 2, "d_le_4": lambda d: d <= FAMILY_D, "any": lambda d: True}


def episode_events(record, max_links=relatedness.MAX_LINKS):
    """One row per catch event: (has a family member, number of members, the
    catcher's gain, {class: excess r or None})."""
    parent, genome = relatedness._record_tables(record)
    cache = {}
    samples = record["samples"]
    steps = [s for s, _ in samples]
    rows = []
    for event in record["catches"]:
        step, catcher, gain = event[0], int(event[2]), float(event[8])
        k = int(np.searchsorted(steps, step, side="right")) - 1
        population = [int(u) for u, _, _ in samples[max(k, 0)][1]] if samples else []
        uids = sorted(set(population) | {catcher})
        n = len(uids)
        dist = {}
        for u in uids:
            if u != catcher:
                d = relatedness.pedigree_distance(catcher, u, parent, max_links, cache)
                if d is not None:
                    dist[u] = d
        excess = {}
        if n >= 2:
            z = dict(zip(uids, relatedness._standardised(np.stack([genome[u] for u in uids]))[:, relatedness.NEUTRAL]))
            for name, keep in CLASSES.items():
                members = [u for u, d in dist.items() if keep(d)]
                values = [z[catcher] * z[u] for u in members]
                excess[name] = float(np.mean(values)) + 1.0 / (n - 1) if members and np.all(np.isfinite(values)) else None
        else:
            excess = {name: None for name in CLASSES}
        family = sum(1 for d in dist.values() if d <= FAMILY_D)
        rows.append((family > 0, family, gain, excess))
    return rows


def bootstrap(per, resamples=2000, seed=0):
    """per: array of (sum, count) per episode; the pooled mean and its 95% interval."""
    per = np.asarray(per, dtype=float).reshape(-1, 2)

    def stat(rows):
        t = rows.sum(axis=0)
        return t[0] / t[1] if t[1] else np.nan

    point = stat(per)
    rng = np.random.default_rng(seed)
    draws = np.array([stat(per[rng.integers(0, len(per), len(per))]) for _ in range(resamples)]) if len(per) else np.empty(0)
    draws = draws[np.isfinite(draws)]
    return (
        float(point) if np.isfinite(point) else None,
        [float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))] if len(draws) else None,
        int(per[:, 1].sum()) if len(per) else 0,
    )


def screen(records, resamples=2000, seed=0):
    episodes = [episode_events(r) for r in records]
    events = [e for ep in episodes for e in ep]
    relatedness_by_class = {}
    for name in CLASSES:
        per = [
            (sum(e[3][name] for e in ep if e[3][name] is not None), sum(1 for e in ep if e[3][name] is not None)) for ep in episodes
        ]
        point, ci, count = bootstrap(per, resamples, seed)
        relatedness_by_class[name] = {"r_family": point, "r_family_ci": ci, "events": count}
    main = relatedness_by_class["d_le_4"]
    r_low = main["r_family_ci"][0] if main["r_family_ci"] else None
    k_star = 1.0 / r_low if r_low is not None and r_low > 0 else math.inf
    k_run = MARGIN * k_star
    share = sum(e[0] for e in events) / len(events) if events else 0.0
    median_gain = float(np.median([e[2] for e in events])) if events else None
    created = (k_run - 1.0) * C
    with_family = [e[1] for e in events if e[0]]
    checks = {
        "F0_act_happens": share >= MIN_FAMILY_SHARE,
        "F1_transfer_not_food": k_run <= K_MAX,
        "F2_ecology_kept": median_gain is not None and created <= median_gain,
    }
    return {
        "family_d": FAMILY_D,
        "episodes": len(records),
        "catch_events": len(events),
        "events_with_family": sum(e[0] for e in events),
        "family_share": share,
        "mean_family_members": float(np.mean(with_family)) if with_family else None,
        "relatedness": relatedness_by_class,
        "r_low": r_low,
        "k_star": k_star,
        "k_run": k_run,
        "c": C,
        "median_catcher_gain": median_gain,
        "energy_created_per_act": created,
        "checks": checks,
        "verdict": "pass" if all(checks.values()) else "stop",
        "settings": {"FAMILY_D": FAMILY_D, "MIN_FAMILY_SHARE": MIN_FAMILY_SHARE, "K_MAX": K_MAX, "MARGIN": MARGIN, "C": C},
    }


def _json(x):
    return None if isinstance(x, float) and math.isinf(x) else x


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("out")
    parser.add_argument("--from", dest="sources", nargs="+", required=True, metavar="DIR")
    args = parser.parse_args()
    from predpreygrass.evolutionary.continuous_space.eco_evolutionary_kin_selection.run_rung0 import load_records

    records = [r for d in args.sources for r in load_records(Path(d) / "records.jsonl")]
    result = screen(records)
    result = {k: _json(v) for k, v in result.items()}
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "follow_a.json").write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
