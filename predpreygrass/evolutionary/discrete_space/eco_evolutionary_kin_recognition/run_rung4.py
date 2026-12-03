"""Rung 4 on the grid (DESIGN.md, pre-registered 2026-12-03): 5 arms x 8 seeds, 40,000 steps.

Base: eco_evolutionary_ir_sharing's invasion test (c = 1.0, b / c = 3 assumed, 30% of living carnivores turned into
defectors at step 20,000), reputations off (ir_q = ir_o = 0). At step 20,000 each arm switches to its recipient rule
(world.py). Writes runs.json (raw) and output.txt (per-run table, arm summary, gate).

    python -m predpreygrass.evolutionary.discrete_space.eco_evolutionary_kin_recognition.run_rung4 [--workers N] [--out DIR]
    python -m ... run_rung4 --report [--out DIR]     (recompute output.txt from runs.json)

Gate (DESIGN.md), on runs alive at step 40,000; "lost" = defector share < 0.1, "won" = defector share > 0.5, each
needed in at least 75% of the arm's runs alive then (an arm with no run alive fails):
- kin recognition supported: kin_tag lost, falsebeard won, and the controls behave (local lost, global won);
- descent not enough: kin_tag won;
- else inconclusive. If the controls do not behave, the result is not interpreted.
"""

import argparse
import json
import os
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from predpreygrass.evolutionary.discrete_space.eco_evolutionary_ir_sharing import screen as S
from predpreygrass.evolutionary.discrete_space.eco_evolutionary_kin_recognition.world import ARMS, KinTagWorld

HERE = Path(__file__).resolve().parent
SEEDS = tuple(range(8))
STEPS = 40_000
SWITCH = 20_000
EVERY = 500
WINDOW = (20_000, 25_000)
LOST, WON, SHARE = 0.1, 0.5, 0.75


def make_cfg(arm, seed):
    return {
        **S.make_cfg(1.0, "test", seed),
        "ir_q": 0.0,
        "ir_o": 0.0,
        "ir_invade_step": SWITCH,
        "ir_invade_frac": 0.3,
        "kt_arm": arm,
        "kt_switch_step": SWITCH,
        "kt_split": 0.05,
        "kt_log": WINDOW,
    }


def one(job):
    arm, seed, steps = job
    w = KinTagWorld(make_cfg(arm, seed), np.random.default_rng(seed))
    series, end = [], "budget"
    while w.current_step < steps:
        w.step()
        cnt = w.population_counts()
        if cnt["agent"] == 0 or (cnt["carnivore"] == 0 and not w.immigration_active()):
            end = "extinct"
        if w.current_step % EVERY == 0 or end != "budget":
            n, d = w.defector_share()
            series.append((w.current_step, n, d))
        if end != "budget":
            break
    out = {"arm": arm, "seed": seed, "end": end, "end_step": w.current_step, "invaded": getattr(w, "ir_invaded", None)}
    out.update(series=series, stats=dict(w.kt_stats), n_pairs=len(w.kt_pairs))
    if w.kt_pairs:
        P = np.array(w.kt_pairs)
        gd, gr, kin = P[:, 1], P[:, 2], P[:, 3]
        out["r"] = float(np.cov(gd, gr, bias=True)[0, 1] / gd.var()) if gd.var() > 0 else None
        out["po"], out["sib"] = float((kin == 1).mean()), float((kin == 2).mean())
    return out


def fixation_step(series):
    return next((t for t, n, d in series if t > SWITCH and n > 0 and d in (0.0, 1.0)), None)


def verdict(res):
    end = {}
    for a in ARMS:
        end[a] = [s[-1][2] for r in res if r["arm"] == a and r["end"] == "budget" for s in [r["series"]] if s[-1][0] == STEPS]

    def frac(a, f):
        return (sum(f(x) for x in end[a]) / len(end[a])) if end[a] else 0.0

    lost = {a: frac(a, lambda x: x < LOST) >= SHARE for a in ARMS}
    won = {a: frac(a, lambda x: x > WON) >= SHARE for a in ARMS}
    controls = lost["local"] and won["global"]
    if not controls:
        v = "not interpreted (controls did not behave)"
    elif lost["kin_tag"] and won["falsebeard"]:
        v = "kin recognition supported"
    elif won["kin_tag"]:
        v = "descent not enough"
    else:
        v = "inconclusive"
    return {
        "alive_at_end": {a: len(end[a]) for a in ARMS},
        "defector_share_at_end": end,
        "lost": lost,
        "won": won,
        "controls_behave": controls,
        "verdict": v,
    }


def report(res, out):
    def f(x, p=3):
        return "n/a" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{p}f}"

    L = [
        __doc__.split("\n\n")[0],
        "",
        "arm seed | end (step) | invaders | defector share (n) at 20k / 25k / 30k / 40k | "
        "first sample at 0% or 100% | r | parent-offspring | siblings | helps per carnivore-step | no-match share",
    ]
    for r in sorted(res, key=lambda r: (ARMS.index(r["arm"]), r["seed"])):
        d = {t: (n, x) for t, n, x in r["series"]}

        def at(t, d=d):
            return f"{d[t][1]:.2f} ({d[t][0]})" if t in d and d[t][0] > 0 else "n/a"

        st = r["stats"]
        hps = st["helped"] / st["carnivore_steps"] if st["carnivore_steps"] else None
        nm = st["no_match"] / st["encounters"] if st["encounters"] else None
        L.append(
            f"{r['arm']:<11} {r['seed']} | {r['end']} ({r['end_step']}) | {r['invaded']} | "
            + " / ".join(at(t) for t in (20_000, 25_000, 30_000, 40_000))
            + f" | {fixation_step(r['series'])} | {f(r.get('r'))} | {f(r.get('po'))} | {f(r.get('sib'))} | {f(hps, 4)} | {f(nm)}"
        )
    v = verdict(res)
    L.append("")
    for a in ARMS:
        x = v["defector_share_at_end"][a]
        rs = [r["r"] for r in res if r["arm"] == a and r.get("r") is not None and r["n_pairs"] >= 50]
        L.append(
            f"{a:<11}: alive at 40k {len(x)}/{len(SEEDS)}; defector share at 40k {', '.join(f'{y:.2f}' for y in x) or '-'}; "
            f"lost {v['lost'][a]}, won {v['won'][a]}; median r {f(float(np.median(rs)) if rs else None)} (runs >= 50 decisions: {len(rs)})"
        )
    L += ["", f"controls behave: {v['controls_behave']}", f"VERDICT: {v['verdict']}"]
    txt = "\n".join(L) + "\n"
    (out / "output.txt").write_text(txt)
    (out / "verdict.json").write_text(json.dumps(v, indent=1) + "\n")
    print(txt)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=min(40, os.cpu_count() or 1))
    p.add_argument("--out", default=str(HERE / "results"))
    p.add_argument("--steps", type=int, default=STEPS, help="for smoke tests only; the gate needs 40,000")
    p.add_argument("--seeds", type=int, nargs="*", default=list(SEEDS))
    p.add_argument("--report", action="store_true")
    a = p.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if not a.report:
        jobs = [(arm, s, a.steps) for arm in ARMS for s in a.seeds]
        with Pool(a.workers) as pool:
            res = pool.map(one, jobs, chunksize=1)
        (out / "runs.json").write_text(json.dumps(res) + "\n")
    report(json.loads((out / "runs.json").read_text()), out)


if __name__ == "__main__":
    main()
