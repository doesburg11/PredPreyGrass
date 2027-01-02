"""Grow the worlds the test starts from, and save them: eco_evolutionary_erl_coevolution's step1 preset, unchanged
(150x150; prey that evolve and learn, predators with a fixed rule, no predator immigration after step 20,000)."""
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from predpreygrass.evolutionary.discrete_space.eco_evolutionary_erl_coevolution.checkpoint import save_checkpoint
from predpreygrass.evolutionary.discrete_space.eco_evolutionary_erl_coevolution.config import PRESETS
from predpreygrass.evolutionary.discrete_space.eco_evolutionary_erl_coevolution.world import ErlWorld

WORLDS = Path(__file__).parent / "runs" / "worlds"
WARM_STEPS = 22_000
PILOT_SEEDS = list(range(901, 913))
SEEDS = list(range(2001, 2029))


def grow(seed):
    path = WORLDS / f"world_{seed}.pkl"
    if path.exists():
        return seed, "exists"
    t = time.time()
    w = ErlWorld({**PRESETS["step1"], "seed": seed}, np.random.default_rng(seed))
    while w.current_step < WARM_STEPS:
        w.step()
        n = w.population_counts()
        if n["agent"] == 0 or (n["carnivore"] == 0 and not w.immigration_active()):
            (WORLDS / f"extinct_{seed}.txt").write_text(f"{w.current_step} {n}\n")
            return seed, f"extinct at {w.current_step} {n}"
        if w.current_step % 2000 == 0:
            print(seed, w.current_step, n, f"{time.time() - t:.0f}s", flush=True)
    save_checkpoint(w, path)
    return seed, f"saved {n}"


if __name__ == "__main__":
    WORLDS.mkdir(parents=True, exist_ok=True)
    with Pool(28) as pool:
        for r in pool.imap_unordered(grow, PILOT_SEEDS if sys.argv[1:] == ["pilot"] else SEEDS):
            print("DONE", *r, flush=True)
