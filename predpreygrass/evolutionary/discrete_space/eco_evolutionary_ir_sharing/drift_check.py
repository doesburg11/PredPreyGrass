"""Why do defectors disappear? Drift check (2026-12-02; screen, not registered). Same as screen.py (c = 1.0, test arm,
seeds 0-3) with genes expressed vs not expressed (`ir_neutral`: everyone acts as a discriminator; genes inherited
and mutated exactly as before). If the defector class is lost about as often and as early in the neutral runs, the
loss in the screen is consistent with drift through population bottlenecks rather than selection against
defectors. Reports, per run: minimum carnivores before step 20,000, first sample with no defectors, defector share
at steps 5k / 20k / 40k. Hard stop: this one check.
"""
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from predpreygrass.evolutionary.discrete_space.eco_evolutionary_ir_sharing import screen as S
from predpreygrass.evolutionary.discrete_space.eco_evolutionary_ir_sharing.world import IrWorld

HERE = Path(__file__).resolve().parent
SEEDS = (0, 1, 2, 3)
STEPS = 40_000


def one(job):
    neutral, seed = job
    w = IrWorld({**S.make_cfg(1.0, "test", seed), "ir_neutral": neutral}, np.random.default_rng(seed))
    ser, nmin, end = [], 10**9, "budget"
    while w.current_step < STEPS:
        w.step()
        cnt = w.population_counts()
        if w.current_step < 20_000:
            nmin = min(nmin, cnt["carnivore"])
        if cnt["agent"] == 0 or (cnt["carnivore"] == 0 and not w.immigration_active()):
            end = "extinct"
        if w.current_step % 100 == 0 or end != "budget":
            st = w.ir_gene_stats()
            ser.append((w.current_step, st["n"], st.get("defect", float("nan")), st.get("mean_g", float("nan"))))
        if end != "budget":
            break
    return {"neutral": neutral, "seed": seed, "end": end, "end_step": w.current_step, "nmin_warmup": nmin, "series": ser}


def main():
    jobs = [(nt, s) for nt in (False, True) for s in SEEDS]
    with Pool(len(jobs)) as pool:
        res = pool.map(one, jobs)
    (HERE / "drift_runs.json").write_text(json.dumps(res))
    lines = [__doc__.strip(), "", "expressed seed | end (step) | min carnivores before 20k | first step with no defectors (and "
             "never back after 20k?) | defector share at 5k / 20k / 40k | late mean g"]
    for r in res:
        d = {t: (n, D, g) for t, n, D, g in r["series"]}
        first0 = next((t for t, n, D, g in r["series"] if n > 0 and D == 0), None)
        back = any(D > 0 for t, n, D, g in r["series"] if first0 and t > max(first0, 20_000))
        f = lambda t: f"{d[t][1]:.2f}" if t in d and d[t][0] > 0 else " n/a"
        lateg = np.nanmean([g for t, n, D, g in r["series"] if t > 30_000]) if r["end_step"] > 30_000 else float("nan")
        lines.append(f"{'neutral ' if r['neutral'] else 'expressed'} {r['seed']} | {r['end']} ({r['end_step']}) | "
                     f"{r['nmin_warmup']} | {first0} ({'back' if back else 'gone'}) | {f(5000)} {f(20000)} {f(40000)} | {lateg:.3f}")
    txt = "\n".join(lines) + "\n"
    (HERE / "drift_output.txt").write_text(txt)
    print(txt)


if __name__ == "__main__":
    main()
