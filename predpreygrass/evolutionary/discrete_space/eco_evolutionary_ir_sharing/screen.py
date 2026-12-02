"""IR sharing screen (not registered, not a test; agreed 2026-12-02): erl_coevolution step 1 (ERL prey, FSA
carnivores, 150 x 150, immigration until 20k) with carnivore sharing by reputation (world.py), b / c = 3 assumed.
Arms test / shuffled, c in C_VALUES, seeds SEEDS, STEPS steps. Pass (informal, screen): late mean g high and
discriminators common in the test arm, mean g low in the shuffled arm. Hard stop: this one screen.

Usage: python -m predpreygrass.evolutionary.discrete_space.eco_evolutionary_ir_sharing.screen  (writes screen_output.txt)
"""
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from predpreygrass.evolutionary.discrete_space.eco_evolutionary_erl_coevolution.config import PRESETS
from predpreygrass.evolutionary.discrete_space.eco_evolutionary_ir_sharing.world import IrWorld

HERE = Path(__file__).resolve().parent
C_VALUES = (0.5, 1.0)
SEEDS = (0, 1)
STEPS = 40_000
EVERY = 500


def make_cfg(c, arm, seed, sharing=True):
    return {**PRESETS["step1"], "strategy": "ERL", "seed": seed, "ir_sharing": sharing, "ir_arm": arm, "ir_c": c}


def one(job):
    c, arm, seed, steps = job
    t0 = time.time()
    w = IrWorld(make_cfg(c, arm, seed), np.random.default_rng(seed))
    series, end = [], "budget"
    while w.current_step < steps:
        w.step()
        cnt = w.population_counts()
        if cnt["agent"] == 0:
            end = "prey_extinct"
        elif cnt["carnivore"] == 0 and not w.immigration_active():
            end = "carnivore_extinct"
        if w.current_step % EVERY == 0 or end != "budget" or w.current_step == steps:
            series.append({"step": w.current_step, "prey": cnt["agent"], **w.ir_gene_stats(), **dict(w.ir_stats)})
        if end != "budget":
            break
    return {"c": c, "arm": arm, "seed": seed, "end": end, "end_step": w.current_step, "series": series,
            "sec": time.time() - t0}


def main(steps=STEPS):
    jobs = [(c, arm, s, steps) for c in C_VALUES for arm in ("test", "shuffled") for s in SEEDS]
    with Pool(len(jobs)) as pool:
        res = pool.map(one, jobs)
    (HERE / "screen_runs.json").write_text(json.dumps(res))
    report(res, steps)


def report(res, steps=STEPS):
    lines = [__doc__.split("\n\n")[0], "", f"{steps} steps; late = samples after step {steps // 2 + 10_000 if steps >= 40_000 else steps // 2}. "
             "Columns: c arm seed | end (step) | late mean carnivores, prey | late mean g, mean b | late disc / uncond / "
             "defector | encounters per bite, help per encounter (after warm-up) | sec"]
    for r in res:
        cut = steps // 2 + 10_000 if steps >= 40_000 else steps // 2
        LA = [x for x in r["series"] if x["step"] > cut]
        L = [x for x in LA if "mean_g" in x]       # gene means: conditional on living carnivores
        m = lambda k: np.mean([x[k] for x in (LA if k in ("n", "prey") else L)]) if (LA if k in ("n", "prey") else L) else float("nan")
        s0 = next((x for x in r["series"] if x["step"] == 20_000), None)
        s1 = r["series"][-1] if r["series"] else None
        ok = s0 is not None and s1["step"] > 20_000
        db = (s1["bites"] - s0["bites"]) if ok else 0
        de = (s1["encounters"] - s0["encounters"]) if ok else 0
        dh = (s1["helped"] - s0["helped"]) if ok else 0
        lines.append(f"{r['c']:<4} {r['arm']:<8} {r['seed']} | {r['end']} ({r['end_step']}) | {m('n'):6.1f} {m('prey'):7.1f} | "
                     f"{m('mean_g'):.3f} {m('mean_b'):.3f} | {m('disc'):.2f} {m('uncond'):.2f} {m('defect'):.2f} | "
                     + (f"{de / max(db, 1):.3f} {dh / max(de, 1):.3f}" if ok else "  n/a   n/a") + f" | {r['sec']:.0f}")
    txt = "\n".join(lines) + "\n"
    (HERE / "screen_output.txt").write_text(txt)
    print(txt)


if __name__ == "__main__":
    if "--report" in sys.argv:
        report(json.loads((HERE / "screen_runs.json").read_text()))
    else:
        main(int(sys.argv[1]) if len(sys.argv) > 1 else STEPS)
