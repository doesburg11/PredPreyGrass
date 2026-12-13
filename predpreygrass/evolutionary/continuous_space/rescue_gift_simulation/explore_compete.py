"""After the verdict of the second check (RESULTS.md section 2), not registered: why did giving vanish with mutation?

Fresh runs as "from_giving" (new seeds), stopped every 100,000 steps to count types and standing.

    .conda/bin/python -m predpreygrass.evolutionary.continuous_space.rescue_gift_simulation.explore_compete
"""

import gzip
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from predpreygrass.evolutionary.continuous_space.rescue_gift_simulation import compete as c

RUNS, EVERY, TIMES = 28, 100_000, 100


def trace(task) -> dict:
    family, shuffled, b = task
    r = np.random.default_rng([900_400, family, shuffled, b])
    st = c.start(r, c.GIVER, family, shuffled)
    rows = []
    for _ in range(TIMES):
        o = c.run(st, EVERY, c.draw(r), family, shuffled, c.MU)
        lab = st["label"][: st["n"]]
        rows.append([float((lab // 4 % 2 == 0).mean()), *np.bincount(lab % 4, minlength=4) / len(lab), o["asked"], o["made"]])
    return {"family": family, "shuffled": shuffled, "b": b, "rows": rows}


def main() -> None:
    todo = [(f, s, b) for f in (False, True) for s in (False, True) for b in range(RUNS)]
    with ProcessPoolExecutor(28) as pool:
        out = list(pool.map(trace, todo))
    with gzip.open(Path(__file__).parent / "data" / "compete" / "explore.json.gz", "wt") as f:
        json.dump(out, f)
    for f in (False, True):
        for s in (False, True):
            x = np.array([q["rows"] for q in out if q["family"] == f and q["shuffled"] == s])  # run, time, value
            gone = x[:, :, 0] == 0
            stuck = [int(np.argmax(g)) for g in gone if g.any()]
            print(f"family {f}, shuffled {s}: runs in which nobody was in good standing at some count {len(stuck)}/{len(x)},",
                  "median time (steps)", EVERY * (1 + np.median(stuck)) if stuck else None,
                  "; ever good again", sum(bool((~g[np.argmax(g):]).any()) for g in gone if g.any()))
            if stuck:
                at = np.array([q[max(np.argmax(g) - 1, 0), :5] for q, g in zip(x, gone, strict=True) if g.any()])
                print("  one count earlier: good standing and types (giver, non, always, half)", at.mean(0).round(2))
            for a, b in ((0, 5), (5, 20), (50, 100)):
                m = x[:, a:b].mean((0, 1))
                print(f"  counts {a}-{b}: good standing {m[0]:.2f}, types {m[1:5].round(2)}, made/asked {x[:, a:b, 6].sum() / x[:, a:b, 5].sum():.2f}")


if __name__ == "__main__":
    main()
