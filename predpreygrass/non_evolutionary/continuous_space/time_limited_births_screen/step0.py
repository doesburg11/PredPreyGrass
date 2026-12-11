"""Step 0 of RESULTS.md section 1: play the trained BE-01 checkpoint in its
own, unchanged world and record every predator's physics steps.

For each episode a compressed file data/step0/episode_<seed>.npz holds one
row per living predator per physics step (in the order of the base
environment's energy step, SPEC.md sections 5-6):

    t        physics step (0-based) of the episode
    pid      predator number (predator_<pid>)
    e_before energy at the start of the energy step (before catches)
    offered  sum of offered catch energy this step (0.5 x prey energy at the
             catch, before the cap)
    catches  number of catches this step
    cost     cost paid this step (resting + speed cost x |v|)
    starved  1 if it starved this step
    birth    1 if it gave birth this step
    blocked  1 if it was at or above the threshold and acting but the
             population cap or the ID pool blocked its birth

plus per predator its birth step (-1 for founders) and per episode its
length and how it ended.

Usage, from the repository root:

    .conda/bin/python -m predpreygrass.non_evolutionary.continuous_space.time_limited_births_screen.step0 \\
        [--episodes 100] [--seed 90000] [--workers 16]
"""

import argparse
import json
import os
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from predpreygrass.non_evolutionary.continuous_space.base_environment_continuous.checkpoints import (
    checkpoint_env_config,
    load_modules,
)
from predpreygrass.non_evolutionary.continuous_space.base_environment_continuous.environment import (
    PredPreyGrassContinuous,
)
from predpreygrass.non_evolutionary.continuous_space.base_environment_continuous.tournament import classify, sample_actions

MODULE = Path(__file__).resolve().parent
BASE = MODULE.parent / "base_environment_continuous"
BE01 = BASE / "runs" / "base_environment_continuous_2026-10-13_11-25-07_420466" / "checkpoint"
DATA = MODULE / "data" / "step0"
FIRST_SEED = 90000
EPISODES = 100
FIELDS = ("t", "pid", "e_before", "offered", "catches", "cost", "starved", "birth", "blocked")


def pid_of(agent_id):
    return int(agent_id.split("_")[1])


class Recorder:
    """Wraps the environment's energy and reproduction steps and records one
    row per living predator per physics step. Only reads state; the episode
    is the same as without the recorder (tested)."""

    def __init__(self, env):
        self.env = env
        self.rows = {name: [] for name in FIELDS}
        self.born_at = {}
        self._energy = env._energy
        self._reproduce = env._reproduce
        env._energy = self.energy
        env._reproduce = self.reproduce
        self.pending = {}

    def energy(self, catches, eaten, terminateds, truncateds, infos):
        env = self.env
        t = env.time_step - 1  # _physics_step has already counted this step
        offered, count = {}, {}
        for predator, prey_energy in catches:
            if predator.alive:
                offered[predator.id] = offered.get(predator.id, 0.0) + env.catch_efficiency * prey_energy
                count[predator.id] = count.get(predator.id, 0) + 1
        before = {}
        for p in env.predators:
            cost = env.resting_cost["predator"] + env.speed_cost["predator"] * p.velocity.mag()
            before[p.id] = (p, p.energy, cost)
        self._energy(catches, eaten, terminateds, truncateds, infos)
        self.flush()  # rows of a step whose _reproduce was skipped
        for agent_id, (p, e_before, cost) in before.items():
            self.pending[agent_id] = {
                "t": t,
                "pid": pid_of(agent_id),
                "e_before": e_before,
                "offered": offered.get(agent_id, 0.0),
                "catches": count.get(agent_id, 0),
                "cost": cost,
                "starved": int(not p.alive),
                "birth": 0,
                "blocked": 0,
            }

    def reproduce(self, rewards, terminateds, truncateds, infos):
        env = self.env
        active = set(env.active)
        candidates = {
            p.id for p in env.predators if p.energy >= env.threshold["predator"] and p.id in active
        }
        born = self._reproduce(rewards, terminateds, truncateds, infos)
        parents = {parent for child, parent in born if child.startswith("predator")}
        for child, parent in born:
            if child.startswith("predator"):
                self.born_at[pid_of(child)] = env.time_step - 1
        for agent_id in candidates - parents:
            self.pending[agent_id]["blocked"] = 1
        for agent_id in parents:
            self.pending[agent_id]["birth"] = 1
        self.flush()
        return born

    def flush(self):
        for row in self.pending.values():
            for name in FIELDS:
                self.rows[name].append(row[name])
        self.pending = {}

    def restore(self):
        self.env._energy = self._energy
        self.env._reproduce = self._reproduce


def play(seed, checkpoint=BE01, out_dir=DATA):
    import torch

    torch.set_num_threads(1)
    env = PredPreyGrassContinuous(checkpoint_env_config(checkpoint))
    modules = load_modules(checkpoint)
    generator = torch.Generator().manual_seed(seed)
    recorder = Recorder(env)
    try:
        obs, _ = env.reset(seed=seed)
        while True:
            ordered = {agent: obs[agent] for agent in sorted(obs)}
            actions = sample_actions(modules, ordered, generator)
            obs, _, terms, truncs, _ = env.step(actions)
            # _reproduce is skipped when no agent is left acting; keep the
            # energy step's rows of that physics step.
            recorder.flush()
            if terms["__all__"] or truncs["__all__"]:
                break
    finally:
        recorder.restore()
    rows = {name: np.asarray(values) for name, values in recorder.rows.items()}
    rows["t"] = rows["t"].astype(np.int32)
    rows["pid"] = rows["pid"].astype(np.int32)
    for name in ("catches", "starved", "birth", "blocked"):
        rows[name] = rows[name].astype(np.int8)
    for name in ("e_before", "offered", "cost"):
        rows[name] = rows[name].astype(np.float64)
    born = np.array(sorted(recorder.born_at.items()), dtype=np.int32).reshape(-1, 2)
    info = {
        "seed": seed,
        "physics_steps": env.time_step,
        "outcome": classify(len(env.predators), len(env.prey)),
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_dir / f"episode_{seed}.npz", born=born, info=json.dumps(info), **rows)
    return info


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=EPISODES)
    parser.add_argument("--seed", type=int, default=FIRST_SEED)
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    if (args.episodes, args.seed) != (EPISODES, FIRST_SEED):
        raise SystemExit("step 0 is registered with 100 episodes on seeds 90000-90099")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    seeds = list(range(args.seed, args.seed + args.episodes))
    with Pool(args.workers) as pool:
        for info in pool.imap_unordered(play, seeds):
            print(json.dumps(info), flush=True)


if __name__ == "__main__":
    main()
