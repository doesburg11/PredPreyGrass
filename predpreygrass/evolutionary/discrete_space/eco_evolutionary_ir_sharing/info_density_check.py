"""Information-density measurement (2026-12-02; measurement only, not registered; agreed with the user as the last
step before closing the IR ladder). The invasion test's test arm with local recipients (as relatedness_check.py,
seeds 0-7, up to step 25,000, logging only, no extra draws). Window steps 20,000-24,999:
  informed share = share of sharing decisions in which the donor has ever (in its lifetime) observed an act by the
    recipient (an upper bound; the ladder's comparison counts only the same step, a lower bound);
  observers per act = observations of the donor by carnivores other than the recipient, per encounter (as in the ladder);
  decisions per carnivore-step = encounters / living carnivores summed over the window's steps (ladder: 10).
Compared with EvolvedCooperation ladder/side_info_density/probe_info.py (rung 17a2).
"""
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from predpreygrass.evolutionary.discrete_space.eco_evolutionary_ir_sharing import screen as S
from predpreygrass.evolutionary.discrete_space.eco_evolutionary_ir_sharing.world import IrWorld

HERE = Path(__file__).resolve().parent
SEEDS, STEPS, WIN = tuple(range(8)), 25_000, (20_000, 25_000)


def one(seed):
    cfg = {**S.make_cfg(1.0, "test", seed), "ir_invade_step": 20_000, "ir_invade_frac": 0.3, "ir_log": WIN}
    w = IrWorld(cfg, np.random.default_rng(seed))
    cs, o0, e0 = 0, None, None
    while w.current_step < STEPS:
        if w.current_step == WIN[0]:
            o0, e0 = w.ir_stats["obs_nonrec"], w.ir_stats["encounters"]
        w.step()
        cnt = w.population_counts()
        if cnt["agent"] == 0 or (cnt["carnivore"] == 0 and not w.immigration_active()):
            return {"seed": seed, "end": "extinct", "end_step": w.current_step}
        if w.current_step > WIN[0]:
            cs += cnt["carnivore"]
    P = np.array([p[4] for p in w.ir_pairs], float)
    enc = w.ir_stats["encounters"] - e0
    return {"seed": seed, "end": "budget", "end_step": w.current_step, "decisions": len(P),
            "informed": float(P.mean()), "obs_per_act": (w.ir_stats["obs_nonrec"] - o0) / enc,
            "dec_per_cstep": enc / cs, "mean_n": cs / (STEPS - WIN[0])}


def main():
    with Pool(len(SEEDS)) as p:
        res = p.map(one, SEEDS)
    L = [__doc__.strip(), "", "seed | end | decisions | informed share (lifetime) | observers per act | decisions per carnivore-step | mean carnivores"]
    for r in res:
        if r["end"] != "budget":
            L.append(f"{r['seed']} | extinct ({r['end_step']}) | n/a"); continue
        L.append(f"{r['seed']} | budget | {r['decisions']} | {r['informed']:.3f} | {r['obs_per_act']:.2f} | {r['dec_per_cstep']:.4f} | {r['mean_n']:.0f}")
    ok = [r for r in res if r["end"] == "budget"]
    L += ["", f"runs {len(ok)}/{len(SEEDS)}; mean informed share {np.mean([r['informed'] for r in ok]):.3f}; "
              f"mean observers per act {np.mean([r['obs_per_act'] for r in ok]):.2f}; "
              f"mean decisions per carnivore-step {np.mean([r['dec_per_cstep'] for r in ok]):.4f}"]
    txt = "\n".join(L) + "\n"
    (HERE / "info_density_output.txt").write_text(txt)
    print(txt)


if __name__ == "__main__":
    main()
