"""Darwinian pilot using the original discrete ecology without PPO."""
import argparse
import json
from collections import Counter
import numpy as np
from predpreygrass.non_evolutionary.discrete_space.base_environment_discrete.predpreygrass_rllib_env import PredPreyGrass
from predpreygrass.non_evolutionary.discrete_space.base_environment_discrete.config_env import config_env


class KinEnvironment(PredPreyGrass):
    def __init__(self, config=None, *, dispersal="local", mutation=0.0, selection=False):
        super().__init__(config)
        self.dispersal = dispersal
        self.mutation = mutation
        self.selection = selection

    def reset(self, *, seed=None, options=None):
        obs, info = super().reset(seed=seed, options=options)
        self.gen_rng = np.random.default_rng(seed)
        founders = list(self.prey_positions)
        alleles = self.gen_rng.permutation(np.arange(len(founders)) % 2)
        self.records = {a: (None, a, int(g)) for a, g in zip(founders, alleles)}
        self.birth_parents = {}
        return obs, info

    def _find_available_spawn_position(self, reference_position, occupied_positions):
        parents = [a for a, p in self.agent_positions.items() if p == reference_position]
        if len(parents) != 1:
            raise RuntimeError("Ambiguous parent position")
        parent = parents[0]
        if parent.startswith("prey_") and self.dispersal == "random":
            free = sorted((x, y) for x in range(self.grid_size)
                          for y in range(self.grid_size) if (x, y) not in occupied_positions)
            pos = free[self.rng.integers(len(free))] if free else None
        else:
            pos = super()._find_available_spawn_position(reference_position, occupied_positions)
        if pos is not None and parent.startswith("prey_"):
            child = f"prey_{self._next_prey_idx}"
            _, lineage, allele = self.records[parent]
            if self.gen_rng.random() < self.mutation:
                allele = 1 - allele
            self.records[child] = (parent, lineage, allele)
            self.birth_parents[child] = parent
        return pos

    def step(self, action_dict):
        # Positive control only: inherited metabolic advantage, not altruism.
        # Apply before original depletion, and keep grid energy synchronized.
        if self.selection and self.current_step < self.max_steps:
            for a in action_dict:
                if a in self.prey_positions and self.records[a][2] == 1:
                    self.agent_energies[a] += self.energy_loss_per_step_prey * 0.5
                    self.grid_world_state[2, *self.agent_positions[a]] = self.agent_energies[a]
        return super().step(action_dict)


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
        score = -min((np.max(np.abs(t-p)) for t in target), default=0)
        if len(threats):
            score += 2 * min(np.max(np.abs(t-p)) for t in threats)
        scores.append(score + rng.uniform(0, 0.1))
    return int(np.argmax(scores))


def metrics(env):
    ids = list(env.prey_positions)
    n = len(ids)
    counts = Counter(env.records[a][1] for a in ids)
    baseline = sum(v*(v-1) for v in counts.values()) / (n*(n-1)) if n > 1 else None
    pairs = [(a,b) for i,a in enumerate(ids) for b in ids[i+1:]
             if max(abs(x-y) for x,y in zip(env.prey_positions[a], env.prey_positions[b])) <= 2]
    local = sum(env.records[a][1] == env.records[b][1] for a,b in pairs)/len(pairs) if pairs else None
    return dict(step=env.current_step, prey=n, predators=len(env.predator_positions),
                births=env.episode_births["prey"], local_pairs=len(pairs),
                local_identity=local, global_identity=baseline,
                excess_identity=local-baseline if local is not None and baseline is not None else None,
                allele_frequency=sum(env.records[a][2] for a in ids)/n if n else None)


def run(seed, steps, dispersal="local", selection=False, mutation=0.0):
    cfg = dict(config_env, max_steps=steps)
    env = KinEnvironment(cfg, dispersal=dispersal, selection=selection, mutation=mutation)
    obs, _ = env.reset(seed=seed)
    rng = np.random.default_rng(seed)
    rows = [metrics(env)]
    for _ in range(steps):
        actions = {a: policy(env,a,obs[a],rng) for a in env.agents if a in env.agent_positions}
        obs, _, done, trunc, _ = env.step(actions)
        rows.append(metrics(env))
        if done["__all__"] or trunc["__all__"]:
            break
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--experiment", choices=["KS-01","KS-02"], required=True)
    p.add_argument("--steps", type=int, default=1000)
    p.add_argument("--seeds", type=int, default=20)
    args = p.parse_args()
    for seed in range(args.seeds):
        for condition in (False, True):
            rows = run(seed,args.steps,
                       dispersal="random" if args.experiment=="KS-02" and condition else "local",
                       selection=args.experiment=="KS-01" and condition)
            print(json.dumps(dict(seed=seed, treatment=condition, rows=rows)))

if __name__ == "__main__":
    main()
