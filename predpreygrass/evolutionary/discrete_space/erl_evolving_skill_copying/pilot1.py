"""Pilot 1: can predators born with little or no skill keep a population going? Everybody unwilling, or everybody willing."""
import json, time
from multiprocessing import Pool
from pathlib import Path
import numpy as np
from predpreygrass.evolutionary.discrete_space.erl_skill_copying.assay import places
from predpreygrass.evolutionary.discrete_space.erl_skill_copying.worlds import WORLDS
from predpreygrass.evolutionary.discrete_space.erl_evolving_skill_copying.evolve import founder_net, run
SPEEDS = {"fast": (0.5, 0.2), "own": (0.05, 0.02)}
def job(a):
    world, inborn, speed, will = a
    p = WORLDS / f"world_{world}.pkl"; n = places(p); rng = np.random.default_rng([world, 7])
    return a, n, run(p, [founder_net(rng, inborn) for _ in range(n)], [will] * n, "learned", 5000, world, SPEEDS[speed])
if __name__ == "__main__":
    t = time.time(); out = []
    jobs = [(w, s, v, k) for s in (0, .1, .2, .3, 1) for v in SPEEDS for k in (0, 1) for w in (901, 904, 907)]
    with Pool(30) as pool:
        for a, n, r in pool.imap_unordered(job, jobs, chunksize=1):
            out.append((a, n, r)); e = r[-1]
            print(a, "start", n, "end step", e["step"], "pred", e["predators"], "prey", e["prey"], "gen", e["generation"], "chase", e["chase_genes"], e["chase_now"], f"{time.time()-t:.0f}s", flush=True)
    Path(__file__).with_name("runs").joinpath("pilot1.json").write_text(json.dumps(out))
