"""Pilot 2: does willingness to copy spread from 10%, among predators born with a tenth of the hunting rule?"""
import json, sys, time
from multiprocessing import Pool
from pathlib import Path
import numpy as np
from predpreygrass.evolutionary.discrete_space.erl_skill_copying.assay import places
from predpreygrass.evolutionary.discrete_space.erl_skill_copying.worlds import WORLDS, PILOT_SEEDS
from predpreygrass.evolutionary.discrete_space.erl_evolving_skill_copying.evolve import ARMS, founder_net, run
SPEEDS = {"fast": (0.5, 0.2), "own": (0.05, 0.02)}
def job(a):
    world, speed, arm = a
    p = WORLDS / f"world_{world}.pkl"; n = places(p); rng = np.random.default_rng([world, 8])
    nets = [founder_net(rng, 0.1) for _ in range(n)]
    will = np.zeros(n, int); will[rng.choice(n, max(1, round(0.1 * n)), replace=False)] = 1
    return a, n, run(p, nets, will, arm, 5000, world + 5000, SPEEDS[speed], 250)
if __name__ == "__main__":
    t = time.time(); out = []
    jobs = [(w, s, a) for s in SPEEDS for w in PILOT_SEEDS for a in ARMS]
    with Pool(30) as pool:
        for a, n, r in pool.imap_unordered(job, jobs, chunksize=1):
            out.append((a, n, r)); e = r[-1]
            print(a, "start", n, "| " + " ".join(f"{x['willing']/max(1,x['predators']):.2f}" for x in r[3::4]), "| end", e["step"], e["predators"], f"{time.time()-t:.0f}s", flush=True)
    Path(__file__).with_name("runs").joinpath("pilot2.json").write_text(json.dumps(out))
    for s in SPEEDS:
        for a in ARMS:
            f = [r[-1]["willing"] / max(1, r[-1]["predators"]) for (w, s2, a2), n, r in out if (s2, a2) == (s, a)]
            print("SUMMARY", s, a, "mean", round(np.mean(f), 3), "sorted", np.round(sorted(f), 2))
