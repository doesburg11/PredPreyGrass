"""Pilot of the repaired standing rule: a gift to anybody earns good standing (PILOT_REPAIR.md).

.conda/bin/python -m predpreygrass.evolutionary.continuous_space.rescue_gift_simulation.pilot_repair
"""

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from predpreygrass.evolutionary.continuous_space.rescue_gift_simulation import compete as c
from predpreygrass.evolutionary.continuous_space.rescue_gift_simulation import world as w

RUNS, GO = 28, 14
SEED = 900_500
OUT = Path(__file__).parent / "data" / "pilot_repair.json"


def one(task) -> dict:
    shuffled, b = task
    r = np.random.default_rng([SEED, shuffled, b])
    st = w.new(c.draw(r))
    st["label"][: st["n"]] = c.GIVER
    c.run(st, c.BURNIN, c.draw(r), True, shuffled, restore=True)
    o = c.run(st, c.RUN_STEPS, c.draw(r), True, shuffled, c.MU, chunks=c.CHUNKS, restore=True)
    good = float((st["label"][: st["n"]] // 4 % 2 == 0).mean()) if st["n"] else 0.0
    return {"shuffled": shuffled, "b": b, "alive": st["n"], "people": o["people"].tolist(), "good_at_end": good,
            **{k: o[k] for k in ("falls", "asked", "made", "refused")}}


def summary(rows) -> dict:
    out = {}
    for name, s in (("true", False), ("shuffled", True)):
        q = [r for r in rows if r["shuffled"] == s]
        x = c.shares(q)
        p = np.array([np.array(r["people"])[c.CHUNKS // 2 :].sum(0) for r in q])
        out[name] = {"runs": len(q), "giving_lasts": c.lasts(x), "lost": int((x.mean(1) >= c.HIGH).sum()),
                     "not_giving_per_run": sorted(x.mean(1).round(3).tolist()), "types_giver_non_always_half": (p.sum(0) / p.sum()).round(3).tolist(),
                     "made_per_asked": sum(r["made"] for r in q) / max(sum(r["asked"] for r in q), 1),
                     "good_at_end": float(np.mean([r["good_at_end"] for r in q]))}
    out["outcome"] = "GO ON" if out["true"]["giving_lasts"] >= GO else "STOP"
    return out


def main() -> None:
    if OUT.exists():
        raise SystemExit(f"{OUT} exists")
    with ProcessPoolExecutor(28) as pool:
        jobs = [pool.submit(one, (s, b)) for s in (False, True) for b in range(RUNS)]
        try:
            rows = [j.result() for j in jobs]
        except BaseException:
            pool.shutdown(wait=False, cancel_futures=True)  # no further runs after a failure
            raise
    v = summary(rows)
    OUT.write_text(json.dumps({"summary": v, "runs": rows}))
    print(json.dumps(v, indent=1))


if __name__ == "__main__":
    main()
