"""Unregistered check, made after the verdict (RESULTS.md section 5): intervals for the registered split of benefit and
cost by the sex of giver and receiver, Shared world. Same resampling of whole episodes within each model as the screen,
with its own seed. It cannot change the verdict.

    .conda/bin/python -m predpreygrass.non_evolutionary.discrete_space.complementary_gift_screen.by_sex_check <dir>
"""
from __future__ import annotations

import gzip
import json
import sys
from pathlib import Path

from predpreygrass.non_evolutionary.discrete_space.complementary_gift_screen import screen

SEED = 3


def by_sex(records) -> dict:
    shared = screen.split(records, "shared")
    out = {}
    for cell in screen.CELLS:
        out[cell] = {}
        for giver_female in (False, True):
            for receiver_female in (False, True):
                keep = lambda t, g=giver_female, r=receiver_female: t["giver_female"] == g and t["receiver_female"] == r  # noqa: E731
                tables = [screen.table(rs, cell, keep) for rs in shared.values()]
                pooled = screen.measures(sum(t.sum(axis=0) for t in tables))
                boot = [screen.measures(total) for total in screen.resamples(tables, screen.INTERVALS, SEED)]
                name = f"{'female' if giver_female else 'male'} to {'female' if receiver_female else 'male'}"
                out[cell][name] = {
                    "pairs": pooled["pairs"], "benefit": pooled["benefit"], "cost": pooled["cost"], "all_births": pooled["all_births"],
                    "intervals": {"benefit": screen.interval([b["benefit"] for b in boot]),
                                  "cost": screen.interval([b["cost"] for b in boot]),
                                  "benefit_minus_3_cost": screen.interval([b["benefit"] - screen.RATIO * b["cost"] for b in boot]),
                                  "all_births": screen.interval([b["all_births"] for b in boot])}}
    return out


def main() -> None:
    out = Path(sys.argv[1])
    plain, packed = out / "episodes.jsonl", out / "episodes.jsonl.gz"
    if not plain.exists():  # the repository holds the packed file only
        plain = out / "episodes.unpacked.jsonl"
        plain.write_bytes(gzip.decompress(packed.read_bytes()))
    result = by_sex(screen.load(plain))
    (out / "by_sex_unregistered.json").write_text(json.dumps(result, indent=1))
    for cell, kinds in result.items():
        for name, r in kinds.items():
            i = r["intervals"]
            print(f"{cell:12s} {name:16s} pairs {r['pairs']:5d}  B {r['benefit']:.3f} [{i['benefit'][0]:.3f}, {i['benefit'][1]:.3f}]"
                  f"  C {r['cost']:.3f} [{i['cost'][0]:.3f}, {i['cost'][1]:.3f}]"
                  f"  B-3C [{i['benefit_minus_3_cost'][0]:.3f}, {i['benefit_minus_3_cost'][1]:.3f}]")


if __name__ == "__main__":
    main()
