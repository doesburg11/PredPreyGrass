"""Relatedness check (2026-12-02; measurement screen, not registered). Re-runs the invasion test's test arm
(invasion_check.py: c = 1.0, 30% of living carnivores set to defectors at step 20,000) with local recipients
(ir_global False, as invasion_check) and global recipients (ir_global True, as kin_check), seeds 0-7, up to step
25,000, with logging only (no random draws; local runs must reproduce invasion_output's defector shares at 25,000).
Logged: every sharing encounter in steps 20,000-24,999 (donor g, recipient g, pedigree link).
Readout fixed before the run, per run with >= 50 encounters and donor g variance > 0:
  r = regression of recipient g on donor g across encounters (Hamilton's relatedness in this trait);
  shares of encounters between parent and offspring, and between siblings (same parent).
Prediction if help to relatives explains the earlier results: local median r above c / b = 1/3 (Hamilton's rule with
b / c = 3) and global r near 0. Limits: r measures assortment of the trait g among interacting pairs, whatever its
cause (descent or spatial clustering); pedigree shares separate close kin only.
Hard stop: this one measurement.
"""
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from predpreygrass.evolutionary.discrete_space.eco_evolutionary_ir_sharing import screen as S
from predpreygrass.evolutionary.discrete_space.eco_evolutionary_ir_sharing.world import IrWorld

HERE = Path(__file__).resolve().parent
SEEDS = tuple(range(8))
ARMS = ("local", "global")
STEPS = 25_000
WIN = (20_000, 25_000)


def one(job):
    arm, seed = job
    cfg = {**S.make_cfg(1.0, "test", seed), "ir_invade_step": 20_000, "ir_invade_frac": 0.3,
           "ir_global": arm == "global", "ir_log": WIN}
    w = IrWorld(cfg, np.random.default_rng(seed))
    end = "budget"
    while w.current_step < STEPS:
        w.step()
        cnt = w.population_counts()
        if cnt["agent"] == 0 or (cnt["carnivore"] == 0 and not w.immigration_active()):
            end = "extinct"
            break
    st = w.ir_gene_stats()
    out = {"arm": arm, "seed": seed, "end": end, "end_step": w.current_step, "n": st["n"],
           "defect_end": st.get("defect"), "n_enc": len(w.ir_pairs)}
    if w.ir_pairs:
        P = np.array(w.ir_pairs)
        gd, gr, kin = P[:, 1], P[:, 2], P[:, 3]  # column 4 (informed) added later, used by info_density_check
        out["var_gd"] = float(gd.var())
        out["r"] = float(np.cov(gd, gr, bias=True)[0, 1] / gd.var()) if gd.var() > 0 else None
        out["po"], out["sib"] = float((kin == 1).mean()), float((kin == 2).mean())
    return out


def main():
    jobs = [(a, s) for a in ARMS for s in SEEDS]
    with Pool(len(jobs)) as pool:
        res = pool.map(one, jobs)
    (HERE / "relatedness_runs.json").write_text(json.dumps(res))
    L = [__doc__.strip(), "", "arm seed | end (step) | encounters | r | parent-offspring | siblings | defector share at end"]
    for r in res:
        f = lambda k: f"{r[k]:.3f}" if r.get(k) is not None else "n/a"
        L.append(f"{r['arm']:<6} {r['seed']} | {r['end']} ({r['end_step']}) | {r['n_enc']} | {f('r')} | {f('po')} | {f('sib')} | {f('defect_end')}")
    L.append("")
    for a in ARMS:
        ok = [r for r in res if r["arm"] == a and r["n_enc"] >= 50 and r.get("r") is not None]
        rs = [r["r"] for r in ok]
        L.append(f"{a:<6}: valid runs {len(ok)}/{len(SEEDS)}; median r {np.median(rs) if rs else float('nan'):.3f} "
                 f"(range {min(rs) if rs else float('nan'):.3f}-{max(rs) if rs else float('nan'):.3f}); runs with r > 1/3: {sum(x > 1/3 for x in rs)}; "
                 f"mean parent-offspring {np.mean([r['po'] for r in ok]) if ok else float('nan'):.3f}, siblings {np.mean([r['sib'] for r in ok]) if ok else float('nan'):.3f}")
    txt = "\n".join(L) + "\n"
    (HERE / "relatedness_output.txt").write_text(txt)
    print(txt)


if __name__ == "__main__":
    main()
