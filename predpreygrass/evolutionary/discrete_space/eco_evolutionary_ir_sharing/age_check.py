"""Recipient-age measurement (2026-12-02; logging only, not registered; asked by the user). Same runs as
relatedness_check.py's local arm (test arm, invasion at 20,000, seeds 0-7, up to 25,000, no extra draws). For every
sharing encounter in steps 20,000-24,999: recipient age (steps since birth) and the family link with direction.
Question: is the help to relatives mostly help from parents to newborns next to them?
Founders/immigrants (no parent recorded) are reported separately; their age counts from their spawn step.
"""
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from predpreygrass.evolutionary.discrete_space.eco_evolutionary_ir_sharing import screen as S
from predpreygrass.evolutionary.discrete_space.eco_evolutionary_ir_sharing.world import IrWorld

HERE = Path(__file__).resolve().parent
SEEDS, STEPS, WIN = tuple(range(8)), 25_000, (20_000, 25_000)
BINS = (0, 5, 20, 100, 500, 10**9)


def one(seed):
    cfg = {**S.make_cfg(1.0, "test", seed), "ir_invade_step": 20_000, "ir_invade_frac": 0.3, "ir_log": WIN}
    w = IrWorld(cfg, np.random.default_rng(seed))
    while w.current_step < STEPS:
        w.step()
        cnt = w.population_counts()
        if cnt["agent"] == 0 or (cnt["carnivore"] == 0 and not w.immigration_active()):
            return {"seed": seed, "end": w.current_step}
    P = w.ir_pairs
    age = np.array([p[5] for p in P]); par = np.array([p[6] for p in P]); kin = np.array([p[3] for p in P])
    alive = [c for c in w.carnivores if c.alive]
    hist = lambda m: [float(((age >= lo) & (age < hi) & m).sum() / max(m.sum(), 1)) for lo, hi in zip(BINS, BINS[1:])]
    return {"seed": seed, "end": None, "n": len(P), "par_to_child": float(par.mean()), "child_to_par": float(((kin == 1) & ~par).mean()),
            "sib": float((kin == 2).mean()), "age_all": hist(np.ones(len(P), bool)), "age_par": hist(par),
            "age_sib": hist(kin == 2), "med_age_all": float(np.median(age)), "med_age_par": float(np.median(age[par])) if par.any() else None,
            "med_pop_age": float(np.median([w.current_step - c.born_step for c in alive]))}


def main():
    with Pool(len(SEEDS)) as p:
        res = p.map(one, SEEDS)
    lab = " / ".join(f"{a}-{b - 1}" if b < 10**9 else f"{a}+" for a, b in zip(BINS, BINS[1:]))
    L = [__doc__.strip(), "", f"age bins (steps): {lab}", ""]
    ok = [r for r in res if r["end"] is None]
    for r in res:
        if r["end"] is not None:
            L.append(f"seed {r['seed']}: extinct at {r['end']}"); continue
        f = lambda v: " / ".join(f"{x:.2f}" for x in v)
        L.append(f"seed {r['seed']}: {r['n']} encounters; parent->offspring {r['par_to_child']:.3f}, offspring->parent {r['child_to_par']:.3f}, siblings {r['sib']:.3f}")
        L.append(f"   recipient age, all encounters: {f(r['age_all'])} (median {r['med_age_all']:.0f}; living population median age at 25,000: {r['med_pop_age']:.0f})")
        L.append(f"   recipient age, parent->offspring: {f(r['age_par'])} (median {r['med_age_par']:.0f})")
        L.append(f"   recipient age, siblings: {f(r['age_sib'])}")
    m = lambda k: np.mean([r[k] for r in ok], axis=0)
    L += ["", f"means over {len(ok)} runs: parent->offspring {m('par_to_child'):.3f}, offspring->parent {m('child_to_par'):.3f}, siblings {m('sib'):.3f}",
          "  age shares all: " + " / ".join(f"{x:.2f}" for x in m("age_all")),
          "  age shares parent->offspring: " + " / ".join(f"{x:.2f}" for x in m("age_par")),
          "  age shares siblings: " + " / ".join(f"{x:.2f}" for x in m("age_sib"))]
    txt = "\n".join(L) + "\n"
    (HERE / "age_output.txt").write_text(txt)
    print(txt)


if __name__ == "__main__":
    main()
