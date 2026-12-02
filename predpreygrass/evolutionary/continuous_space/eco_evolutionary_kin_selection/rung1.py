"""Rung 1 of the kin selection ladder (DESIGN.md, pre-registered
2026-12-02): the theory screen. Reads rung 0's kin records and decides whether
the rung-2 helping act can pay under Hamilton's rule in this world.

The rung-2 act: at a catch, the catcher gives c energy and the recipient (the
nearest other hunter within kin_help_radius, as rung 0 records) gains b = k c.
With fitness taken as linear in energy, Hamilton's rule r b > c becomes
r k > 1, so k must exceed k* = 1 / r.

Fixed in advance (not tuned to any result):

- r: the lower end of the 95% interval of the catch recipients' excess r on
  the neutral gene (relatedness.catch_gate), r_low; k* = 1 / r_low;
- k_run = MARGIN * k*: the k rung 2 needs for helping to pay with margin;
- C = 0.5 energy per act.

Passes only if all four hold (pooled over the arm's episodes):

- F0, the act happens: at least MIN_RECIPIENT_SHARE of catch events (one per
  catcher) have a recipient;
- F1, the act is a transfer, not a food source: k_run <= K_MAX;
- F2, rung 0's world still describes rung 2's: the energy the act creates,
  (k_run - 1) C, is at most MAX_CREATED_SHARE (1: the act at most doubles a
  catch) of the median catcher's gain at catches with a recipient. Food
  creation itself cannot pass for kin selection, because rung 2's
  global-recipient control creates the same energy;
- F3, the benefit is not lost to the cap: in at least MIN_HEADROOM_SHARE of
  those events, the recipient's headroom (energy cap - its energy) is at
  least k_run C.

Also reported, not tested: the share of catches whose gain the cap cut, and
the median energy lost to it (energy a catcher could give at no cost).

    python -m predpreygrass.evolutionary.continuous_space.eco_evolutionary_kin_selection.rung1 OUT --from DIR [DIR ...]

reads DIR/records.jsonl (run_rung0.py) and writes OUT/rung1.json.
"""

import argparse
import json
import math
from pathlib import Path

import numpy as np

from predpreygrass.evolutionary.continuous_space.eco_evolutionary_kin_selection import relatedness

K_MAX = 5.0
MARGIN = 1.25
C = 0.5
MIN_RECIPIENT_SHARE = 0.25
MAX_CREATED_SHARE = 1.0
MIN_HEADROOM_SHARE = 0.75


def screen(records, resamples=2000, seed=0):
    gate = relatedness.catch_gate(records, resamples=resamples, seed=seed)
    events = [e for r in records for e in r["catches"]]
    with_recipient = [e for e in events if e[3] is not None]
    cap_of = {}
    for r in records:
        for e in r["catches"]:
            cap_of[id(e)] = r.get("energy_max", 24.0)
    r_low = gate["r_catch_excess_ci"][0] if gate["r_catch_excess_ci"] else None
    k_star = 1.0 / r_low if r_low is not None and r_low > 0 else math.inf
    k_run = MARGIN * k_star
    out = {
        "relatedness": gate,
        "r_low": r_low,
        "k_star": k_star,
        "k_run": k_run,
        "c": C,
        "catch_events": len(events),
        "events_with_recipient": len(with_recipient),
    }
    share = len(with_recipient) / len(events) if events else 0.0
    gains = np.array([e[8] for e in with_recipient], dtype=float)
    median_gain = float(np.median(gains)) if len(gains) else None
    headroom = np.array([cap_of[id(e)] - e[9] for e in with_recipient], dtype=float)
    created = (k_run - 1.0) * C
    out["recipient_share"] = share
    out["median_catcher_gain"] = median_gain
    out["energy_created_per_act"] = created
    out["headroom_share"] = float(np.mean(headroom >= k_run * C)) if len(headroom) and math.isfinite(k_run) else 0.0
    cut = [e for e in events if e[7] - e[8] > 1e-9]
    out["capped_share"] = len(cut) / len(events) if events else None
    out["median_energy_lost_to_cap"] = float(np.median([e[7] - e[8] for e in cut])) if cut else 0.0
    checks = {
        "F0_act_happens": share >= MIN_RECIPIENT_SHARE,
        "F1_transfer_not_food": math.isfinite(k_run) and k_run <= K_MAX,
        "F2_ecology_kept": median_gain is not None and math.isfinite(created) and created <= MAX_CREATED_SHARE * median_gain,
        "F3_benefit_not_capped": out["headroom_share"] >= MIN_HEADROOM_SHARE,
    }
    out["checks"] = checks
    out["verdict"] = "pass" if all(checks.values()) else "stop"
    out["settings"] = {
        "K_MAX": K_MAX,
        "MARGIN": MARGIN,
        "C": C,
        "MIN_RECIPIENT_SHARE": MIN_RECIPIENT_SHARE,
        "MAX_CREATED_SHARE": MAX_CREATED_SHARE,
        "MIN_HEADROOM_SHARE": MIN_HEADROOM_SHARE,
    }
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("out")
    parser.add_argument("--from", dest="sources", nargs="+", required=True, metavar="DIR")
    args = parser.parse_args()
    records = [
        json.loads(line) for d in args.sources for line in (Path(d) / "records.jsonl").read_text().splitlines() if line.strip()
    ]
    result = screen(records)
    Path(args.out).mkdir(parents=True, exist_ok=True)
    (Path(args.out) / "rung1.json").write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
