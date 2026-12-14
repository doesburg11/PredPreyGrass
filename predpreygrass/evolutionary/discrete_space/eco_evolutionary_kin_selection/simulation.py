"""Darwinian pilot (KS-00 to KS-02) on the original discrete ecology, without PPO.

The engine (`base_environment_discrete`) is imported and not changed. In a fresh episode with
the default arguments and the same actions, `KinEnvironment` is step-for-step identical to it (KS-00, see
test_simulation.py). The one intended difference is that a second reset() starts clean.
"""
import argparse
import gzip
import json
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait

import numpy as np

from predpreygrass.non_evolutionary.discrete_space.base_environment_discrete.config_env import config_env
from predpreygrass.non_evolutionary.discrete_space.base_environment_discrete.predpreygrass_rllib_env import PredPreyGrass

NEIGHBOUR_RADIUS = 2  # Chebyshev distance that counts as "local"
# Second seed word, so that the gene and policy streams differ from the engine's default_rng(seed).
GENE_STREAM, POLICY_STREAM = 1, 2


class KinEnvironment(PredPreyGrass):
    """Original ecology plus prey ancestry records and two optional treatments.

    dispersal: "local" is the engine's own birth rule (the first free cell above, below, left or right of the parent,
    else a random free cell); "random" puts newborn PREY on a uniformly drawn free cell.
    selection: prey with allele 1 pay half the energy loss per step (a direct benefit to the bearer, not help).
    """

    def __init__(self, config=None, *, dispersal="local", mutation=0.0, selection=False):
        if dispersal not in ("local", "random"):
            raise ValueError(f"unknown dispersal: {dispersal}")
        super().__init__(config)
        self.dispersal = dispersal
        self.mutation = mutation
        self.selection = selection
        self._caught = []

    def reset(self, *, seed=None, options=None):
        # The engine keeps the previous episode's per-species positions on reset; drop them here.
        self.predator_positions = {}
        self.prey_positions = {}
        obs, info = super().reset(seed=seed, options=options)
        # Same contract as the engine: reseed only when a seed is given.
        if seed is not None:
            self.gen_rng = np.random.default_rng([seed, GENE_STREAM])
        elif not hasattr(self, "gen_rng"):
            self.gen_rng = np.random.default_rng()
        founders = list(self.prey_positions)
        alleles = self.gen_rng.permutation(np.arange(len(founders)) % 2)
        # prey -> (parent, founder lineage, allele)
        self.records = {a: (None, a, int(g)) for a, g in zip(founders, alleles)}
        self.birth_parents = {}
        # prey -> birth step, death step (None while alive), cause of death, number of offspring
        self.lives = {a: dict(birth=0, death=None, cause=None, offspring=0) for a in founders}
        return obs, info

    def _find_available_spawn_position(self, reference_position, occupied_positions):
        # The engine passes the parent's own position object, so identity (not equality) finds the parent
        # also when two animals stand on the same cell.
        parents = [a for a, p in self.agent_positions.items() if p is reference_position]
        if len(parents) != 1:
            raise RuntimeError(f"expected one parent at {reference_position}, found {parents}")
        parent = parents[0]
        is_prey = parent.startswith("prey_")
        if is_prey and self.dispersal == "random":
            free = [(x, y) for x in range(self.grid_size) for y in range(self.grid_size)
                    if (x, y) not in occupied_positions]
            pos = free[self.rng.integers(len(free))] if free else None
        else:
            pos = super()._find_available_spawn_position(reference_position, occupied_positions)
        if pos is not None and is_prey:
            child = f"prey_{self._next_prey_idx}"
            _, lineage, allele = self.records[parent]
            if self.gen_rng.random() < self.mutation:
                allele = 1 - allele
            self.records[child] = (parent, lineage, allele)
            self.birth_parents[child] = parent
            self.lives[child] = dict(birth=self.current_step + 1, death=None, cause=None, offspring=0)
            self.lives[parent]["offspring"] += 1
        return pos

    def _get_observation(self, agent):
        # Read-only hook for the cause of death. On a catch the engine adds the predator to agents_just_ate and at
        # once asks for the prey's last observation, so the number of predators is then one ahead of our list.
        if agent.startswith("prey_"):
            if sum(a.startswith("predator_") for a in self.agents_just_ate) > len(self._caught):
                self._caught.append(agent)
        return super()._get_observation(agent)

    def step(self, action_dict):
        if self.current_step >= self.max_steps:
            return super().step(action_dict)  # truncation only, nothing happens in the world
        before = list(self.prey_positions)
        # Positive control only: inherited metabolic advantage, not altruism.
        # Applied before the engine's depletion, with the grid energy kept in step.
        if self.selection:
            for a in action_dict:
                if a in self.prey_positions and self.records[a][2] == 1:
                    self.agent_energies[a] += self.energy_loss_per_step_prey * 0.5
                    self.grid_world_state[2, *self.agent_positions[a]] = self.agent_energies[a]
        self._caught = []
        result = super().step(action_dict)
        for a in before:
            if a not in self.prey_positions:
                self.lives[a].update(death=self.current_step, cause="caught" if a in self._caught else "starved")
        return result


def policy(env, agent, obs, rng):
    """Fixed local sensory heuristic; no kin labels or learned weights."""
    c = obs.shape[1] // 2
    predator = agent.startswith("predator_")
    target = np.argwhere(obs[2 if predator else 3] > 0)
    threats = np.argwhere(obs[1] > 0) if not predator else []
    scores = []
    for dx, dy in env.action_to_move_tuple.values():
        p = np.array([c + dx, c + dy])
        if obs[0, *p] or ((dx or dy) and obs[1 if predator else 2, *p] > 0):
            scores.append(-np.inf)
            continue
        score = -min((np.max(np.abs(t - p)) for t in target), default=0)
        if len(threats):
            score += 2 * min(np.max(np.abs(t - p)) for t in threats)
        scores.append(score + rng.uniform(0, 0.1))
    return int(np.argmax(scores))


def pair_identity(lineages, positions, radius=NEIGHBOUR_RADIUS):
    """(number of local pairs, local identity, global identity) over distinct pairs; None where undefined."""
    n = len(lineages)
    if n < 2:
        return 0, None, None
    codes = np.unique(np.asarray(lineages), return_inverse=True)[1]
    pos = np.asarray(positions)
    i, j = np.triu_indices(n, 1)
    same = codes[i] == codes[j]
    near = np.abs(pos[i] - pos[j]).max(axis=1) <= radius
    k = int(near.sum())
    return k, (float(same[near].mean()) if k else None), float(same.mean())


def metrics(env):
    ids = list(env.prey_positions)
    n = len(ids)
    pairs, local, baseline = pair_identity([env.records[a][1] for a in ids], [env.prey_positions[a] for a in ids])
    defined = local is not None
    counts = Counter()
    for a, life in env.lives.items():
        g = env.records[a][2]
        counts["births", g] += life["offspring"]  # by the PARENT's allele
        if life["death"] is not None:
            counts[life["cause"], g] += 1
    return dict(step=env.current_step, prey=n, predators=len(env.predator_positions),
                births=env.episode_births["prey"], local_pairs=pairs,
                local_identity=local, global_identity=baseline,
                excess_identity=local - baseline if defined else None,
                # Identity of neighbours relative to the population, 0 = like random pairs, 1 = always same
                # founder. Undefined once a single founder lineage is left.
                local_relatedness=(local - baseline) / (1 - baseline) if defined and baseline < 1 else None,
                lineages=len({env.records[a][1] for a in ids}),
                allele_frequency=sum(env.records[a][2] for a in ids) / n if n else None,
                births_by_allele=[counts["births", 0], counts["births", 1]],
                starved_by_allele=[counts["starved", 0], counts["starved", 1]],
                caught_by_allele=[counts["caught", 0], counts["caught", 1]])


def heuristic_actions(env, obs, agents, rng):
    return {a: policy(env, a, obs[a], rng) for a in agents}


def run(seed, steps, dispersal="local", selection=False, mutation=0.0, continue_after_end=True,
        choose_actions=heuristic_actions):
    """One simulation. Row t of `rows` is the world after t steps.

    The engine ends an episode when either species is gone. `episode_end` is that step (or `steps`). With
    `continue_after_end` the same world is stepped on without predators until `steps` or until no prey are left:
    an extension beyond the original episode, to be reported apart from it.
    """
    env = KinEnvironment(dict(config_env, max_steps=steps), dispersal=dispersal, selection=selection,
                         mutation=mutation)
    obs, _ = env.reset(seed=seed)
    rng = np.random.default_rng([seed, POLICY_STREAM])
    rows = [metrics(env)]
    episode_end, end_reason = None, None
    for _ in range(steps):
        actions = choose_actions(env, obs, [a for a in env.agents if a in env.agent_positions], rng)
        obs, _, done, _, _ = env.step(actions)
        rows.append(metrics(env))
        if done["__all__"] and episode_end is None:
            episode_end = env.current_step
            gone = [name for name, left in (("predators", env.predator_positions), ("prey", env.prey_positions))
                    if not left]
            end_reason = "+".join(gone) + " extinct"
            if not continue_after_end:
                break
        if not env.prey_positions:
            break
    if episode_end is None:
        episode_end, end_reason = env.current_step, "step limit"
    lives = [dict(id=a, parent=env.records[a][0], lineage=env.records[a][1], allele=env.records[a][2], **life)
             for a, life in env.lives.items()]
    return dict(episode_end=episode_end, end_reason=end_reason,
                prey_ids_exhausted=env._next_prey_idx >= env.n_possible_prey, rows=rows, lives=lives)


def _job(job):
    experiment, seed, condition, steps = job
    out = run(seed, steps, dispersal="random" if experiment == "KS-02" and condition else "local",
              selection=experiment == "KS-01" and condition)
    return dict(experiment=experiment, seed=seed, treatment=condition, **out)


def run_jobs(function, jobs, workers):
    """Results in job order. At most `workers` jobs are handed out at a time, and none after a failure."""
    results, running, waiting = {}, {}, list(enumerate(jobs))
    with ProcessPoolExecutor(workers) as pool:
        while waiting or running:
            while waiting and len(running) < workers:
                i, job = waiting.pop(0)
                running[pool.submit(function, job)] = i
            for future in wait(running, return_when=FIRST_COMPLETED).done:
                results[running.pop(future)] = future.result()
    return [results[i] for i in range(len(results))]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--experiment", choices=["KS-01", "KS-02"], required=True)
    p.add_argument("--steps", type=int, default=1000)
    p.add_argument("--seeds", type=int, default=20)
    p.add_argument("--first-seed", type=int, default=0)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--output", required=True, help="new .jsonl.gz file, one run per line")
    args = p.parse_args()
    jobs = [(args.experiment, seed, condition, args.steps)
            for seed in range(args.first_seed, args.first_seed + args.seeds) for condition in (False, True)]
    with gzip.open(args.output, "xt") as f:
        for record in run_jobs(_job, jobs, args.workers):
            f.write(json.dumps(record) + "\n")
            print(record["experiment"], record["seed"], record["treatment"], record["episode_end"],
                  record["end_reason"], flush=True)


if __name__ == "__main__":
    main()
