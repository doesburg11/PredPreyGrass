"""Encounter screen of the direct-reciprocity goal rung (stated in README.md before this was run; no strategies, no
selection). Six variants (rule P x gift none/all x births local/global; rule R x gift all x births local/global),
seeds SEEDS, STEPS steps on the erl_coevolution step-1 world.

Usage: python -m predpreygrass.evolutionary.discrete_space.eco_evolutionary_dr_sharing.screen [steps] [processes]
(writes screen_runs.json and screen_output.txt); --report rebuilds the text from the json.
"""
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from predpreygrass.evolutionary.discrete_space.eco_evolutionary_erl_coevolution.config import PRESETS
from predpreygrass.evolutionary.discrete_space.eco_evolutionary_dr_sharing.world import DrProbeWorld

HERE = Path(__file__).resolve().parent
VARIANTS = (("partner", "none", "local"), ("partner", "none", "global"), ("partner", "all", "local"),
            ("partner", "all", "global"), ("random", "all", "local"), ("random", "all", "global"))
SEEDS = (100, 101, 102, 103)
STEPS = 30_000
WARM = 20_000          # immigration ends
W_END = 25_000         # turns in steps WARM + 1 .. W_END are scored for a return up to the run's last step
MIN_SCORED = 200       # a run with fewer scored turns counts as not usable (bars 1 to 4)
BARS = {"runs": 3, "w": 0.50, "kin": 0.05, "steps_25": 100_000}
# The world counts steps 1 .. STEPS (the counter is raised before the actions of a step).


def make_cfg(rule, gift, birth, seed):
    return {**PRESETS["step1"], "strategy": "ERL", "seed": seed, "dr_on": True, "dr_rule": rule, "dr_gift": gift,
            "dr_birth": birth}


def measure(turns, warm=WARM, w_end=W_END, steps=STEPS):
    """turns: list of (step, donor, recipient, kin, informed) in order of occurrence. Scored for a return: turns in
    steps warm + 1 .. w_end; a return is a later turn in the other direction up to step `steps`. Informed and kin
    shares: turns in steps warm + 1 .. steps."""
    turns = [t for t in turns if t[0] <= steps]
    last = {}                                    # (donor, recipient) -> index of the pair's last turn
    for i, t in enumerate(turns):
        last[(t[1], t[2])] = i
    scored = [(i, t) for i, t in enumerate(turns) if warm < t[0] <= w_end]
    late = [t for t in turns if t[0] > warm]
    out = {"scored": len(scored), "late": len(late)}
    out["w"] = float(np.mean([last.get((t[2], t[1]), -1) > i for i, t in scored])) if scored else float("nan")
    out["informed"] = float(np.mean([t[4] for t in late])) if late else float("nan")
    out["kin"] = float(np.mean([t[3] > 0 for t in late])) if late else float("nan")
    out["kin_parent"] = float(np.mean([t[3] == 1 for t in late])) if late else float("nan")
    return out


def one(job):
    rule, gift, birth, seed, steps = job
    t0 = time.time()
    w = DrProbeWorld(make_cfg(rule, gift, birth, seed), np.random.default_rng(seed))
    end, csteps, d0 = "budget", 0, None
    while w.current_step < steps:
        if w.current_step == WARM:
            d0 = sum(w.deaths["carnivore"].values())
        w.step()
        cnt = w.population_counts()
        if w.current_step > WARM:
            csteps += cnt["carnivore"]
        if cnt["agent"] == 0:
            end = "prey_extinct"
        elif cnt["carnivore"] == 0 and not w.immigration_active():
            end = "carnivore_extinct"
        if end != "budget":
            break
    out = {"rule": rule, "gift": gift, "birth": birth, "seed": seed, "end": end, "end_step": w.current_step,
           "sec": time.time() - t0, **dict(w.dr_stats)}
    if end == "budget" and steps > WARM:
        span = steps - WARM
        mean_n = csteps / span
        deaths = sum(w.deaths["carnivore"].values()) - d0
        late = [t for t in w.dr_turns if t[0] > WARM]
        out.update(mean_n=mean_n, prey_end=cnt["agent"], deaths=deaths, csteps=csteps,
                   turnovers_10k=deaths / mean_n * 10_000 / span, turns=[[int(x) for x in t] for t in late])
    return out


def usable(r, steps):
    """A run counts for the bars if it reached the last step with both species and has enough scored turns."""
    return r["end"] == "budget" and r["end_step"] == steps and r.get("scored", 0) >= MIN_SCORED


def report(res, steps):
    for r in res:
        if isinstance(r.get("turns"), list):      # extinct runs keep only the turn count under this key
            m = measure([tuple(t) for t in r["turns"]], steps=steps)
            r.update(m, turns_per_cstep=m["late"] / r["csteps"])
    L = [__doc__.split("\n\n")[0], "", f"{steps} steps; w from turns in steps {WARM + 1}-{W_END}, returns up to step {steps}; other measures from steps {WARM + 1}-{steps}.",
         "rule gift birth seed | end (step) | predators, prey at end | turns per predator-step | w | informed | kin "
         "(parent-offspring) | turnovers per 10k steps | sec"]
    for r in res:
        head = f"{r['rule']:<7} {r['gift']:<4} {r['birth']:<6} {r['seed']} | {r['end']} ({r['end_step']})"
        if "w" not in r:
            L.append(head + " | n/a")
            continue
        L.append(head + f" | {r['mean_n']:6.1f} {r['prey_end']:5d} | {r['turns_per_cstep']:.4f} | {r['w']:.3f} | "
                 f"{r['informed']:.3f} | {r['kin']:.3f} ({r['kin_parent']:.3f}) | {r['turnovers_10k']:.2f} | {r['sec']:.0f}")
    L += ["", f"variant | usable runs (reached the last step, both species alive, >= {MIN_SCORED} scored turns) | median: predators, w, informed, kin, turnovers per 10k steps, steps for 25 turnovers"]
    med = {}
    for v in VARIANTS:
        ok = [r for r in res if (r["rule"], r["gift"], r["birth"]) == v and usable(r, steps)]
        n_all = sum((r["rule"], r["gift"], r["birth"]) == v for r in res)
        if not ok:
            med[v] = None
            L.append(f"{' '.join(v)} | 0/{n_all} | n/a")
            continue
        m = {k: float(np.median([r[k] for r in ok])) for k in ("mean_n", "w", "informed", "kin", "turnovers_10k")}
        m["n"] = len(ok)
        m["steps_25"] = 25 / m["turnovers_10k"] * 10_000 if m["turnovers_10k"] > 0 else float("inf")
        med[v] = m
        L.append(f"{' '.join(v)} | {len(ok)}/{n_all} | {m['mean_n']:.1f}, {m['w']:.3f}, {m['informed']:.3f}, {m['kin']:.3f}, "
                 f"{m['turnovers_10k']:.2f}, {m['steps_25']:.0f}")
    pl, pg = med[("partner", "all", "local")], med[("partner", "all", "global")]
    b1 = all(m is not None and m["n"] >= BARS["runs"] for m in med.values())
    b2 = pl is not None and pg is not None and pl["w"] >= BARS["w"] and pg["w"] >= BARS["w"]
    b3 = pg is not None and pg["kin"] <= BARS["kin"]
    b4 = pl is not None and pg is not None and max(pl["steps_25"], pg["steps_25"]) <= BARS["steps_25"]
    L += ["", f"Bar 1 viable (>= {BARS['runs']} of 4 runs in every variant): {'holds' if b1 else 'FAILS'}",
          f"Bar 2 partners meet again (median w >= {BARS['w']}, rule P, gift all, both birth rules): {'holds' if b2 else 'FAILS'}",
          f"Bar 3 global births remove relatives (median kin share <= {BARS['kin']}): {'holds' if b3 else 'FAILS'}",
          f"Bar 4 selection has time (25 turnovers within {BARS['steps_25']} steps, both birth rules): {'holds' if b4 else 'FAILS'}",
          f"Screen: {'PASSED' if (b1 and b2 and b3 and b4) else 'NOT PASSED (kill rule applies)'}"
          if (steps == STEPS and sorted((r["rule"], r["gift"], r["birth"], r["seed"]) for r in res)
              == sorted((*v, s) for v in VARIANTS for s in SEEDS)) else
          "Screen: NO VERDICT (not the stated duration or set of runs; diagnostic only)"]
    txt = "\n".join(L) + "\n"
    (HERE / "screen_output.txt").write_text(txt)
    print(txt)


def main(steps=STEPS, procs=12):
    jobs = [(*v, s, steps) for v in VARIANTS for s in SEEDS]
    with Pool(procs) as pool:
        res = pool.map(one, jobs, chunksize=1)
    (HERE / "screen_runs.json").write_text(json.dumps({"steps": steps, "runs": res}))
    report(res, steps)


if __name__ == "__main__":
    if "--report" in sys.argv:
        d = json.loads((HERE / "screen_runs.json").read_text())
        report(d["runs"], d["steps"])
    else:
        a = [x for x in sys.argv[1:] if not x.startswith("--")]
        main(int(a[0]) if a else STEPS, int(a[1]) if len(a) > 1 else 12)
