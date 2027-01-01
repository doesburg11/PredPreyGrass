"""Run each saved world on, unchanged, and write down where the food, the carnivores and the kills are.
Reading the world draws no random numbers, so the run is the one it would have been anyway."""
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from predpreygrass.evolutionary.discrete_space.eco_evolutionary_erl_coevolution.checkpoint import load_checkpoint
from predpreygrass.evolutionary.discrete_space.eco_evolutionary_erl_coevolution.world import TERRAIN_WALL
from predpreygrass.evolutionary.discrete_space.social_learning_foraging.warmup import PILOT_SEEDS, SEEDS, WORLDS

TRACKS = Path(__file__).parent / "runs" / "tracks"
REC_STEPS, ASK_EVERY = 3000, 50


def snapshot(w, ask):
    """Food (row, col, amount): prey that can be attacked count 1, a prey carcass the part of its energy that is left.
    Carnivores (id, row, col, searching); searching = no prey in sight, only looked up when `ask`."""
    whole = w.cfg["corpse_total_energy"]
    food = [(a.row, a.col, 1.0) for a in w.agents if a.alive and not a.in_tree]
    food += [(*pos, c.energy / whole) for pos, c in w.corpses.items() if c.kind == "agent"]
    first = w.carn_layout["prey"]["pursuit"]
    carn = [(c.carnivore_id, c.row, c.col, int(ask and w._observe_carnivore(c)[first:first + 4].max() == 0))
            for c in w.carnivores if c.alive]
    return np.array(food, np.float32).reshape(-1, 3), np.array(carn, np.int32).reshape(-1, 4)


def log_kills(w, kills, t0):
    """Write (step, killer, row, col) for every prey killed by a carnivore, at the moment of the kill."""
    kill, act, acting = w._kill_agent, w._resolve_carnivore_action, [None]

    def kill_agent(agent, cause):
        if cause == "carnivore" and agent.alive:
            kills.append((w.current_step - t0, acting[0], agent.row, agent.col))
        kill(agent, cause)

    def resolve(carnivore, action):
        acting[0] = carnivore.carnivore_id
        act(carnivore, action)

    w._kill_agent, w._resolve_carnivore_action = kill_agent, resolve


def record(seed):
    src = WORLDS / f"world_{seed}.pkl"
    if not src.exists():
        return seed, "no world"
    t = time.time()
    w = load_checkpoint(src)
    ages, kills, foods, carns = [], [], [], []
    w.on_carnivore_death = lambda c, step: ages.append((step, step - c.born_step, c.kills))
    t0, n_kills = w.current_step, w.carnivore_kills
    log_kills(w, kills, t0)
    for s in range(REC_STEPS + 1):
        f, c = snapshot(w, s % ASK_EVERY == 0)
        foods.append(f)
        carns.append(c)
        if s == REC_STEPS or not w.carnivores or not w.agents:
            break
        w.step()
    assert len(kills) == w.carnivore_kills - n_kills
    TRACKS.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        TRACKS / f"track_{seed}.npz", wall=w.terrain == TERRAIN_WALL, kills=np.array(kills, np.int64).reshape(-1, 4),
        ages=np.array(ages, np.int64).reshape(-1, 3), food=np.concatenate(foods), food_n=[len(x) for x in foods],
        carn=np.concatenate(carns), carn_n=[len(x) for x in carns],
        left=[w.current_step - t0, *w.population_counts().values()])  # steps followed, prey and carnivores alive at the end
    return seed, f"{len(foods)} snapshots, {len(kills)} kills, {time.time() - t:.0f}s"


def main(seeds):
    with Pool(min(len(seeds), 24)) as pool:
        for r in pool.imap_unordered(record, seeds):
            print(*r, flush=True)


if __name__ == "__main__":
    main(PILOT_SEEDS if sys.argv[1:] == ["pilot"] else SEEDS)
