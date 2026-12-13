"""stag_hunt_defection with rare predators that always refuse to join, inherited by their offspring.

The environment and the trained model are those of the module the README GIF comes from. Nothing is retrained.
Marked predators, by arm:
- "refuse": never join;
- "opportunist": follow the learned choice, but step back whenever the other joiners beside the prey can catch it
  without them (when it is needed, alone or in a group, it keeps the learned choice);
- "label": behave as before (the neutral reference).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from predpreygrass.non_evolutionary.discrete_space.project_cooperation import stag_hunt_defection as base_module
from predpreygrass.non_evolutionary.discrete_space.project_cooperation.stag_hunt_defection.config.config_env_stag_hunt_defection import (
    config_env,
)
from predpreygrass.non_evolutionary.discrete_space.project_cooperation.stag_hunt_defection.predpreygrass_rllib_env import (
    PredPreyGrass,
)

CHECKPOINT = (
    Path(base_module.__file__).parent
    / "runs/STAG_HUNT_DEFECT_RABBIT_LOSS_0_01_2026-01-06_00-22-12"
    / "PPO_PredPreyGrass_5d5bc_00000_0_2026-01-06_00-22-12/checkpoint_000049/learner_group/learner/rl_module"
)
ARMS = ("refuse", "opportunist", "label")


def payoff(prey_energy, own_energy, other_joiner_energies, n_other_riders, join, *, cost, fraction, margin=0.0):
    """Energy one predator gets from one prey encounter, given what the others beside the prey do.

    Same rules as PredPreyGrass._handle_team_capture with an equal split and free failed attempts.
    """
    n_joiners = len(other_joiner_energies) + int(join)
    strength = sum(other_joiner_energies) + (own_energy if join else 0.0)
    n_riders = n_other_riders + int(not join)
    if n_joiners == 0 or strength <= prey_energy + margin:
        return 0.0
    pool = prey_energy * fraction if n_riders else 0.0
    return (prey_energy - pool) / n_joiners - cost if join else pool / n_riders


class RecordingWorld(PredPreyGrass):
    """Unchanged rules; records, per encounter and predator, the payoff of joining and of refusing."""

    def reset(self, *, seed=None, options=None):
        self.encounters = []
        self.opportunists = set()
        return super().reset(seed=seed, options=options)

    def _handle_team_capture(self, prey_id):
        row = None
        if not self.terminations.get(prey_id):
            near = [
                p
                for p in self._predators_in_moore_neighborhood(tuple(self.agent_positions[prey_id]))
                if p not in self.agents_just_ate
            ]
            if near and self.opportunists:
                self._free_ride_where_possible(near, float(self.agent_energies[prey_id]))
            if near:
                joined = {p: bool(self.predator_join_intent.get(p, True)) for p in near}
                row = (
                    prey_id,
                    float(self.agent_energies[prey_id]),
                    {p: float(self.agent_energies[p]) for p in near},
                    joined,
                )
        caught = super()._handle_team_capture(prey_id)
        if row is not None:
            self.encounters.append((self.current_step, *row, caught))
        return caught


    def _free_ride_where_possible(self, near, prey_energy):
        """Opportunists step back one by one, weakest first, as long as the remaining joiners still succeed."""
        joiners = {p for p in near if self.predator_join_intent.get(p, True)}
        for p in sorted(joiners & self.opportunists, key=lambda a: (self.agent_energies[a], a)):
            rest = sum(self.agent_energies[q] for q in joiners if q != p)
            if rest > prey_energy + self.team_capture_margin:
                self.predator_join_intent[p] = False
                joiners.discard(p)


def temptation(prey_energy, energies, joined, *, cost, fraction, margin=0.0):
    """Per predator beside the prey: (joined, payoff if joining, payoff if refusing)."""
    out = {}
    for p, own in energies.items():
        others = [energies[q] for q in energies if q != p and joined[q]]
        riders = sum(1 for q in energies if q != p and not joined[q])
        args = (prey_energy, own, others, riders)
        kw = {"cost": cost, "fraction": fraction, "margin": margin}
        out[p] = (joined[p], payoff(*args, True, **kw), payoff(*args, False, **kw))
    return out


def load_policies(path=CHECKPOINT):
    from ray.rllib.core.rl_module.rl_module import RLModule

    return {p.name: RLModule.from_checkpoint(str(p)) for p in sorted(Path(path).iterdir()) if p.is_dir()}


def choose_actions(observations, agents, policies):
    """Greedy actions, as in the module's own evaluation, batched per policy."""
    import torch

    groups: dict[str, list[str]] = {}
    for a in agents:
        groups.setdefault("_".join(a.split("_")[:3]), []).append(a)
    actions = {}
    for pid, ids in groups.items():
        module = policies[pid]
        obs = torch.as_tensor(np.stack([observations[a] for a in ids]), dtype=torch.float32)
        with torch.no_grad():
            logits = module._forward_inference({"obs": obs})["action_dist_inputs"]
        nvec = getattr(module.action_space, "nvec", None)
        if nvec is None:
            for a, act in zip(ids, logits.argmax(-1).tolist()):
                actions[a] = act
        else:
            parts = [part.argmax(-1) for part in torch.split(logits, [int(n) for n in nvec], dim=-1)]
            for a, act in zip(ids, torch.stack(parts, -1).tolist()):
                actions[a] = act
    return actions


def simulate(seed, arm, policies, *, steps=1000, mark_at=None, share=0.1, pool=None, choose=choose_actions, config=None):
    """One run. At step `mark_at` a random `share` of the living predators is marked; offspring inherit the mark."""
    if arm not in ARMS:
        raise ValueError(arm)
    cfg = {**config_env, "max_steps": steps, **(config or {})}
    if pool:
        cfg.update(n_possible_type_1_predators=pool, n_possible_type_1_prey=pool, n_possible_type_2_prey=pool)
    env = RecordingWorld(cfg)
    obs, _ = env.reset(seed=seed)
    agents = list(obs)
    marked: set[str] = set()
    if arm == "opportunist":
        env.opportunists = marked
    seen = set(env.predator_positions)
    marked_founders: list[str] = []
    controls: list[str] = []
    trace = []
    join_steps = total = 0
    catches = {"solo": 0, "joint": 0, "failed": 0, "with_riders": 0}
    tempt = {"n": 0, "pays": 0, "gain": 0.0, "joined_n": 0, "joined_pays": 0, "joined_gain": 0.0, "stakes": 0.0}
    cost, fraction, margin = env.team_capture_join_cost, env.team_capture_scavenger_fraction, env.team_capture_margin
    done = False
    while not done:
        if env.current_step == mark_at and env.predator_positions:
            living = sorted(env.predator_positions, key=lambda a: int(a.rsplit("_", 1)[1]))
            rng = np.random.default_rng([seed, 991])
            k = max(1, round(share * len(living)))
            marked_founders = [living[i] for i in sorted(rng.choice(len(living), k, replace=False))]
            marked.update(marked_founders)
            controls = [a for a in living if a not in marked]
        actions = choose(obs, agents, policies)
        if arm == "refuse":
            for a in marked:
                if a in actions:
                    actions[a] = [actions[a][0], 0]
        for a in env.predator_positions:
            if a in actions and a not in marked:
                total += 1
                join_steps += int(actions[a][1])
        obs, _, term, trunc, _ = env.step(actions)
        # Newborns: inherit the parent's mark. Several generations cannot be born in one step.
        for a in env.predator_positions:
            if a not in seen:
                seen.add(a)
                if env.agent_event_log[a]["parent_id"] in marked:
                    marked.add(a)
        for _, _, prey_energy, energies, joined, caught in env.encounters:
            n_join = sum(joined.values())
            if caught:
                catches["solo" if n_join == 1 else "joint"] += 1
                catches["with_riders"] += int(n_join < len(joined))
            elif n_join:
                catches["failed"] += 1
            kw = {"cost": cost, "fraction": fraction, "margin": margin}
            for p, (did_join, if_join, if_refuse) in temptation(prey_energy, energies, joined, **kw).items():
                if p in marked or (if_join == 0.0 and if_refuse == 0.0):
                    continue
                gain = if_refuse - if_join
                tempt["n"] += 1
                tempt["pays"] += int(gain > 1e-9)
                tempt["gain"] += gain
                tempt["stakes"] += if_join
                if did_join:
                    tempt["joined_n"] += 1
                    tempt["joined_pays"] += int(gain > 1e-9)
                    tempt["joined_gain"] += gain
        env.encounters.clear()
        env.per_step_agent_data.clear()  # only a log; unbounded memory otherwise
        done = bool(term.get("__all__") or trunc.get("__all__"))
        agents = [a for a in obs if not term.get(a, False) and not trunc.get(a, False)]
        if env.current_step % 50 == 0 or done:
            alive = list(env.predator_positions)
            n_prey = [sum(a.startswith(t) for a in env.prey_positions) for t in ("type_1", "type_2")]
            trace.append([env.current_step, len(alive), sum(a in marked for a in alive), *n_prey])

    def offspring(ids):
        rows = []
        for a in ids:
            log = env.agent_event_log[a]
            births = sum(e["t"] >= mark_at for e in log["reproduction_events"])
            end = log["death_step"] if log["death_step"] is not None else env.current_step
            rows.append([births, end - mark_at, int(a in env.predator_positions)])
        return rows

    return {
        "seed": seed,
        "arm": arm,
        "steps": env.current_step,
        "blocked": env.reproduction_blocked_due_to_capacity_predator + env.reproduction_blocked_due_to_capacity_prey,
        "founder_ids": marked_founders,
        "marked_founders": offspring(marked_founders),
        "other_founders": offspring(controls),
        "marked_born": len(marked) - len(marked_founders),
        "marked_end": sum(a in marked for a in env.predator_positions),
        "predators_end": len(env.predator_positions),
        "join_rate_unmarked": join_steps / total if total else None,
        "catches": catches,
        "temptation": tempt,
        "trace": trace,
    }
