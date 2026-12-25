"""How often does the population cap (50 predators, 100 prey) bind? Read-only replay of trained checkpoints.

Usage (from the repository root):
    python -m predpreygrass.non_evolutionary.continuous_space.base_environment_continuous.analysis.cap_binding \
        --episodes 10 --out <json> <run_dir> [<run_dir> ...]

For each physics step (each call of the environment's _reproduce), before births, per species:
  - at_cap: the species is at its cap before births, or reaches it through births in this step;
  - eligible: active animals at or above the birth threshold (pool not exhausted);
  - blocked: eligible parents that get no birth because the cap is reached (in _reproduce's order; pool-blocked
    parents are counted apart);
  - births: births that happen.
Over an episode: share of physics steps at the cap, share of eligible parent-steps blocked, births, and the share of
cap-blocked predator parent-steps at the energy cap (24) (food eaten then is lost). Policies act as in training
(stochastic). Nothing is written to the run directories.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from predpreygrass.non_evolutionary.continuous_space.base_environment_continuous.checkpoints import (
    checkpoint_env_config,
    load_modules,
)
from predpreygrass.non_evolutionary.continuous_space.base_environment_continuous.environment import (
    PredPreyGrassContinuous,
)
from predpreygrass.non_evolutionary.continuous_space.base_environment_continuous.eval import select_actions

SPECIES = ("predator", "prey")


def instrument(env, tally):
    original = env._reproduce

    def wrapped(rewards, terminateds, truncateds, infos):
        active = set(env.active)
        for species, group in (("predator", env.predators), ("prey", env.prey)):
            # Follow _reproduce's own order: parents in list order; each birth uses a cap slot and an ID.
            pop = len(group)
            cap = env.max_population[species]
            slots = cap - pop
            ids = env.pool[species] - env.next_id[species]
            t = tally[species]
            t["steps"] += 1
            t["pop_sum"] += pop
            t["peak"] = max(t["peak"], pop)
            reached = pop >= cap
            for a in group:
                if a.id not in active or a.energy < env.threshold[species]:
                    continue
                t["eligible"] += 1
                if slots > 0 and ids > 0:
                    slots -= 1
                    ids -= 1
                    if slots == 0:
                        reached = True
                elif ids <= 0:
                    t["blocked_by_pool"] += 1
                else:
                    t["blocked"] += 1
                    if species == "predator" and a.energy >= env.max_energy[species] - 1e-9:
                        t["blocked_at_energy_cap"] += 1
            t["at_cap"] += reached
        born = original(rewards, terminateds, truncateds, infos)
        for child, _ in born:
            tally["predator" if child.startswith("predator") else "prey"]["births"] += 1
        return born

    env._reproduce = wrapped


def episode(env, modules, seed):
    tally = {s: dict(steps=0, at_cap=0, eligible=0, blocked=0, births=0, pop_sum=0, blocked_at_energy_cap=0, peak=0, blocked_by_pool=0)
             for s in SPECIES}
    instrument(env, tally)
    generator = torch.Generator().manual_seed(seed)
    obs, _ = env.reset(seed=seed)
    while True:
        acting = {a: obs[a] for a in env.active}
        obs, _, terms, truncs, _ = env.step(select_actions(modules, acting, generator, True))
        if terms["__all__"] or truncs["__all__"]:
            break
    out = {"seed": seed, "physics_steps": env.time_step}
    for s in SPECIES:
        t = tally[s]
        out[s] = dict(
            share_steps_at_cap=t["at_cap"] / max(1, t["steps"]),
            mean_population=t["pop_sum"] / max(1, t["steps"]),
            peak_population=t["peak"],
            eligible_parent_steps=t["eligible"],
            blocked_parent_steps=t["blocked"],
            blocked_by_pool=t["blocked_by_pool"],
            share_eligible_blocked=t["blocked"] / t["eligible"] if t["eligible"] else None,
            births=t["births"],
            blocked_at_energy_cap=t["blocked_at_energy_cap"] if s == "predator" else None,
        )
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--episodes", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    torch.set_num_threads(1)
    results = {}
    for run in args.runs:
        ck = (Path(run) / "checkpoint").resolve()
        cfg = checkpoint_env_config(ck)
        modules = load_modules(ck)
        env = PredPreyGrassContinuous(cfg)
        eps = [episode(env, modules, args.seed + k) for k in range(args.episodes)]
        results[Path(run).name] = dict(
            caps={s: cfg.get(f"reproduction_max_{'predators' if s == 'predator' else 'prey'}") for s in SPECIES},
            episodes=eps)
        p = [e["predator"] for e in eps]
        print(f"{Path(run).name}: predators at cap in {np.mean([x['share_steps_at_cap'] for x in p]):.1%} of steps, "
              f"mean {np.mean([x['mean_population'] for x in p]):.1f}; eligible parent-steps blocked "
              f"{sum(x['blocked_parent_steps'] for x in p) / max(1, sum(x['eligible_parent_steps'] for x in p)):.1%}; "
              f"births {np.mean([x['births'] for x in p]):.0f} per episode", flush=True)
    Path(args.out).write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
