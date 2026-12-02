"""Defector invasion test (2026-12-02; screen, not registered). Same world as screen.py (c = 1.0, 40,000 steps,
immigration until 20,000). At step 20,000 each living carnivore becomes a defector (g = b = 0) with probability 0.3.
Arms: test (reputations), shuffled, neutral (genes not expressed: drift reference), seeds 0-7.
Readout fixed before the run: defector share at steps 25,000 / 30,000 / 40,000 (living carnivores); runs where
defectors are lost / reach a majority by 40,000; arm means over runs alive at 40,000. Prediction if reputations
work as in the ladder: defector share falls in test, rises in shuffled, neutral in between (drift).
Hard stop: this one screen.
"""
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from predpreygrass.evolutionary.discrete_space.eco_evolutionary_ir_sharing import screen as S
from predpreygrass.evolutionary.discrete_space.eco_evolutionary_ir_sharing.world import IrWorld

HERE = Path(__file__).resolve().parent
SEEDS = tuple(range(8))
ARMS = ("test", "shuffled", "neutral")
STEPS = 40_000
MARKS = (20_000, 25_000, 30_000, 40_000)


def one(job):
    arm, seed = job
    cfg = {**S.make_cfg(1.0, "shuffled" if arm == "shuffled" else "test", seed), "ir_neutral": arm == "neutral",
           "ir_invade_step": 20_000, "ir_invade_frac": 0.3}
    w = IrWorld(cfg, np.random.default_rng(seed))
    ser, end = [], "budget"
    while w.current_step < STEPS:
        w.step()
        cnt = w.population_counts()
        if cnt["agent"] == 0 or (cnt["carnivore"] == 0 and not w.immigration_active()):
            end = "extinct"
        if w.current_step % 500 == 0 or end != "budget":
            st = w.ir_gene_stats()
            ser.append((w.current_step, st["n"], st.get("defect", float("nan")), st.get("mean_g", float("nan"))))
        if end != "budget":
            break
    return {"arm": arm, "seed": seed, "end": end, "end_step": w.current_step,
            "invaded": getattr(w, "ir_invaded", None), "series": ser}


def main():
    jobs = [(a, s) for a in ARMS for s in SEEDS]
    with Pool(len(jobs)) as pool:
        res = pool.map(one, jobs)
    (HERE / "invasion_runs.json").write_text(json.dumps(res))
    lines = [__doc__.strip(), "", "arm seed | end (step) | invaders | defector share (n) at 20k after invasion / 25k / 30k / 40k"]
    summ = {}
    for r in res:
        d = {t: (n, D) for t, n, D, g in r["series"]}
        f = lambda t: f"{d[t][1]:.2f} ({d[t][0]})" if t in d and d[t][0] > 0 else "n/a"
        lines.append(f"{r['arm']:<8} {r['seed']} | {r['end']} ({r['end_step']}) | {r['invaded']} | " + " / ".join(f(t) for t in MARKS))
        if r["end"] == "budget" and STEPS in d:
            summ.setdefault(r["arm"], []).append(d[STEPS][1])
    lines.append("")
    for a in ARMS:
        v = summ.get(a, [])
        lines.append(f"{a:<8}: alive at 40k {len(v)}/{len(SEEDS)}; mean defector share {np.mean(v) if v else float('nan'):.3f}; "
                     f"lost {sum(x == 0 for x in v)}, majority {sum(x > 0.5 for x in v)}")
    txt = "\n".join(lines) + "\n"
    (HERE / "invasion_output.txt").write_text(txt)
    print(txt)


if __name__ == "__main__":
    main()
