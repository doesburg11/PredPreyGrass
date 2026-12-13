"""After the verdict, not registered: is the registered fail of world B2 due to one rule at the edge of the ratio bar?
Repeats the registered resampling (same seeds, food correction fixed) and counts for every rule how often it meets the
three bars.

    .conda/bin/python -m predpreygrass.non_evolutionary.continuous_space.rescue_gift_screen.explore [--workers 5]
"""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from predpreygrass.non_evolutionary.continuous_space.rescue_gift_screen import screen as s

OUT = Path(__file__).parent / "data" / "screen"
WORLD = "B2"


def resample(args):
    seed, food = args
    pick = np.random.default_rng(seed).integers(0, len(s._EPISODES), len(s._EPISODES))
    sample = [s._EPISODES[i] for i in pick]
    rows = s.world_result((s.base.calibrate(sample), s.joint_factor(sample)["factor"], WORLD, s.DX, s.H, food))["rows"]
    return [[p[q] for q in s.KEYS] + [p["ratio"], p["cost"], p["effect"], s.meets(p)] for p in rows]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=5)
    a = ap.parse_args()
    v = json.loads((OUT / "verdict.json").read_text())["worlds"][WORLD]
    seeds = np.random.default_rng(s.BOOT_SEED).integers(0, 2**32, s.BOOT)
    with ProcessPoolExecutor(a.workers, initializer=s._load) as pool:
        runs = list(pool.map(resample, [(int(x), v["fine"]["food"]) for x in seeds]))
    rules: dict = {}
    for run in runs:
        for r in run:
            rules.setdefault(tuple(r[:4]), []).append(r[4:])
    table = []
    for key, x in rules.items():
        num = np.array([q[:3] for q in x], float)
        table.append({**dict(zip(s.KEYS, key)), "held": sum(q[3] for q in x) / s.BOOT,
                      **{n: np.percentile(num[:, i], [2.5, 50, 97.5]).tolist() for i, n in enumerate(("ratio", "cost", "effect"))}})
    table.sort(key=lambda p: (-p["held"], -p["effect"][1]))
    c = v["candidate"]
    stable = [p for p in table if p["held"] >= s.BOOT_SHARE]
    out = {"world": WORLD, "resamples": s.BOOT, "rules": len(table), "stable": len(stable),
           "registered_candidate": next(p for p in table if all(p[q] == c[q] for q in s.KEYS)),
           "largest_effect_among_stable": stable[0:1] and max(stable, key=lambda p: p["effect"][1]),
           "highest_ratio_among_stable": stable[0:1] and max(stable, key=lambda p: p["ratio"][1])}
    (OUT / "explore_stability.json").write_text(json.dumps({**out, "table": table}, indent=0))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
