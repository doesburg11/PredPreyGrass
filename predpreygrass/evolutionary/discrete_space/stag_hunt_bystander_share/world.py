"""The world of stag_hunt_inherited_defectors with one dial: the share of a caught prey for those who refuse.

Each seed runs to the mark under the rule the model was trained with. The world at that moment is copied once per
(share, arm); in each copy the share takes its new value and the marked predators behave by their arm:
- "refuse": never join;
- "opportunist": follow the learned choice, but step back whenever the other joiners can catch the prey without them;
- "calculator": follow the learned choice, but step back whenever refusing gives more energy at once than joining;
- "label": behave as before (the neutral reference).
World, payoffs and the first two cheaters are imported from stag_hunt_inherited_defectors, which is not changed.
"""
from __future__ import annotations

import copy

import numpy as np

from predpreygrass.evolutionary.discrete_space.stag_hunt_inherited_defectors.world import (
    RecordingWorld,
    choose_actions,
    config_env,
    load_policies,  # noqa: F401  (used by run.py)
    payoff,
    temptation,
)

ARMS = ("refuse", "opportunist", "calculator", "label")
SHARES = (0.10, 0.30, 0.50, 0.70, 0.90)
EPS = 1e-9  # the same margin as the temptation count, so the calculator takes exactly the encounters counted


class ShareWorld(RecordingWorld):
    """Unchanged rules. With `calculating`, the predators in `opportunists` step back only where it pays at once."""

    calculating = False

    def _free_ride_where_possible(self, near, prey_energy):
        if not self.calculating:
            return super()._free_ride_where_possible(near, prey_energy)
        joiners = {p for p in near if self.predator_join_intent.get(p, True)}
        kw = {
            "cost": self.team_capture_join_cost,
            "fraction": self.team_capture_scavenger_fraction,
            "margin": self.team_capture_margin,
        }
        # One by one, weakest first (as the opportunists do); each sees who stepped back before it.
        for p in sorted(joiners & self.opportunists, key=lambda a: (self.agent_energies[a], a)):
            own = float(self.agent_energies[p])
            others = [float(self.agent_energies[q]) for q in joiners if q != p]
            riders = len(near) - len(joiners)
            if_join = payoff(prey_energy, own, others, riders, True, **kw)
            if_refuse = payoff(prey_energy, own, others, riders, False, **kw)
            if if_refuse - if_join > EPS:
                self.predator_join_intent[p] = False
                joiners.discard(p)


def new_counters():
    return {
        "join_steps": 0,
        "total": 0,
        "catches": {"solo": 0, "joint": 0, "failed": 0, "with_riders": 0},
        "temptation": {
            "n": 0, "pays": 0, "gain": 0.0, "joined_n": 0, "joined_pays": 0, "joined_gain": 0.0, "stakes": 0.0,
            "free_n": 0, "free_pays": 0, "free_gain": 0.0,
            "large_joined_n": 0, "large_joined_pays": 0, "large_joined_gain": 0.0,
            "large_free_n": 0, "large_free_pays": 0, "large_free_gain": 0.0,
        },  # fmt: skip
        # Energy received from catches (for joiners before the joining cost), paid joins, and predator-steps.
        "intake": {
            "marked_join": 0.0, "marked_ride": 0.0, "marked_joins": 0, "marked_steps": 0,
            "other_join": 0.0, "other_ride": 0.0, "other_joins": 0, "other_steps": 0,
        },  # fmt: skip
    }


def count_encounter(counters, encounter, marked, kw):
    """Book one prey encounter in every dict of `counters`. `kw` holds cost, fraction and margin of the payout rule."""
    _, prey_id, prey_energy, energies, joined, caught = encounter
    n_join = sum(joined.values())
    large = prey_id.startswith("type_1")  # large prey; type_2 are rabbits
    for c in counters:
        if caught:
            c["catches"]["solo" if n_join == 1 else "joint"] += 1
            c["catches"]["with_riders"] += int(n_join < len(joined))
        elif n_join:
            c["catches"]["failed"] += 1
    for p, (did_join, if_join, if_refuse) in temptation(prey_energy, energies, joined, **kw).items():
        if caught:  # what this predator really received from the catch; a joiner also paid the cost
            who = "marked" if p in marked else "other"
            for c in counters:
                if did_join:
                    c["intake"][who + "_join"] += if_join + kw["cost"]
                    c["intake"][who + "_joins"] += 1
                else:
                    c["intake"][who + "_ride"] += if_refuse
        if p in marked or (if_join == 0.0 and if_refuse == 0.0):
            continue
        gain = if_refuse - if_join
        for c in counters:
            t = c["temptation"]
            t["n"] += 1
            t["pays"] += int(gain > EPS)
            t["gain"] += gain
            t["stakes"] += if_join
            if did_join:
                free = if_refuse > 0.0  # not needed: the others would have caught the prey without it
                for prefix in ("", "large_") if large else ("",):
                    t[prefix + "joined_n"] += 1
                    t[prefix + "joined_pays"] += int(gain > EPS)
                    t[prefix + "joined_gain"] += gain
                    if free:
                        t[prefix + "free_n"] += 1
                        t[prefix + "free_pays"] += int(gain > EPS)
                        t[prefix + "free_gain"] += gain


def _advance(env, obs, agents, policies, choose, arm, marked, seen, counters, trace, stop_at=None):
    """The loop of the earlier module's `simulate`, until the world ends or reaches step `stop_at`.

    Every dict in `counters` gets the same updates. Returns (observations, agents, done).
    """
    cost, margin = env.team_capture_join_cost, env.team_capture_margin
    fraction = env.team_capture_scavenger_fraction
    kw = {"cost": cost, "fraction": fraction, "margin": margin}
    done = False
    while not done and env.current_step != stop_at:
        actions = choose(obs, agents, policies)
        if arm == "refuse":
            for a in marked:
                if a in actions:
                    actions[a] = [actions[a][0], 0]
        for a in env.predator_positions:
            if a in actions:
                who = "marked" if a in marked else "other"
                for c in counters:
                    c["intake"][who + "_steps"] += 1
                    if a not in marked:
                        c["total"] += 1
                        c["join_steps"] += int(actions[a][1])
        obs, _, term, trunc, _ = env.step(actions)
        # Newborns: inherit the parent's mark. Several generations cannot be born in one step.
        for a in env.predator_positions:
            if a not in seen:
                seen.add(a)
                if env.agent_event_log[a]["parent_id"] in marked:
                    marked.add(a)
        for encounter in env.encounters:
            count_encounter(counters, encounter, marked, kw)
        env.encounters.clear()
        env.per_step_agent_data.clear()  # only a log; unbounded memory otherwise
        done = bool(term.get("__all__") or trunc.get("__all__"))
        agents = [a for a in obs if not term.get(a, False) and not trunc.get(a, False)]
        if env.current_step % 50 == 0 or done:
            alive = list(env.predator_positions)
            n_prey = [sum(a.startswith(t) for a in env.prey_positions) for t in ("type_1", "type_2")]
            trace.append([env.current_step, len(alive), sum(a in marked for a in alive), *n_prey])
    return obs, agents, done


def run_to_mark(seed, policies, *, steps=1000, mark_at=300, mark_share=0.1, pool=None, choose=choose_actions, config=None):
    """Run one seed under the trained rule to step `mark_at` and choose the founders. None if the world ended first."""
    cfg = {**config_env, "max_steps": steps, **(config or {})}
    if pool:
        cfg.update(n_possible_type_1_predators=pool, n_possible_type_1_prey=pool, n_possible_type_2_prey=pool)
    env = ShareWorld(cfg)
    obs, _ = env.reset(seed=seed)
    state = {
        "seed": seed, "env": env, "seen": set(env.predator_positions), "counters": new_counters(), "trace": [],
        "mark_at": mark_at, "choose": choose,
    }  # fmt: skip
    obs, agents, done = _advance(
        env, obs, list(obs), policies, choose, "label", set(), state["seen"], [state["counters"]], state["trace"], mark_at
    )
    state.update(obs=obs, agents=agents, steps=env.current_step)
    if done or not env.predator_positions:
        state["founders"] = state["controls"] = []
        return state
    living = sorted(env.predator_positions, key=lambda a: int(a.rsplit("_", 1)[1]))
    rng = np.random.default_rng([seed, 991])
    k = max(1, round(mark_share * len(living)))
    state["founders"] = [living[i] for i in sorted(rng.choice(len(living), k, replace=False))]
    state["controls"] = [a for a in living if a not in set(state["founders"])]
    return state


def prepare_copy(state, share, arm):
    """A copy of the world at the mark with the new share and the arm's cheaters. The original is left untouched."""
    if arm not in ARMS:
        raise ValueError(arm)
    if not 0.0 < share <= 1.0:
        raise ValueError(share)
    env, obs = copy.deepcopy((state["env"], state["obs"]))
    env.team_capture_scavenger_fraction = float(share)
    marked = set(state["founders"])
    env.opportunists = marked if arm in ("opportunist", "calculator") else set()
    env.calculating = arm == "calculator"
    return env, obs, marked


def continue_from(state, share, arm, policies):
    """One run after the mark, on a copy of the world."""
    env, obs, marked = prepare_copy(state, share, arm)
    mark_at = state["mark_at"]
    full, after = copy.deepcopy(state["counters"]), new_counters()
    trace = [list(row) for row in state["trace"]]
    seen = set(state["seen"])
    _advance(env, obs, list(state["agents"]), policies, state["choose"], arm, marked, seen, [full, after], trace)

    def offspring(ids):
        rows = []
        for a in ids:
            log = env.agent_event_log[a]
            births = sum(e["t"] >= mark_at for e in log["reproduction_events"])
            end = log["death_step"] if log["death_step"] is not None else env.current_step
            rows.append([births, end - mark_at, int(a in env.predator_positions)])
        return rows

    founders = state["founders"]
    return {
        "seed": state["seed"],
        "share": share,
        "arm": arm,
        "usable": True,
        "steps": env.current_step,
        "blocked": env.reproduction_blocked_due_to_capacity_predator + env.reproduction_blocked_due_to_capacity_prey,
        "founder_ids": list(founders),
        "marked_founders": offspring(founders),
        "other_founders": offspring(state["controls"]),
        "marked_born": len(marked) - len(founders),
        "marked_end": sum(a in marked for a in env.predator_positions),
        "predators_end": len(env.predator_positions),
        "join_rate_unmarked": full["join_steps"] / full["total"] if full["total"] else None,
        "catches": full["catches"],
        "temptation": full["temptation"],
        "after": after,
        "trace": trace,
    }


def simulate_seed(seed, policies, *, shares=SHARES, arms=ARMS, **kw):
    """All runs of one seed: one row per (share, arm), or a single row if the world ended before the mark."""
    state = run_to_mark(seed, policies, **kw)
    env = state["env"]
    if not state["founders"]:
        blocked = env.reproduction_blocked_due_to_capacity_predator + env.reproduction_blocked_due_to_capacity_prey
        return [{"seed": seed, "usable": False, "steps": state["steps"], "blocked": blocked}]
    return [continue_from(state, share, arm, policies) for share in shares for arm in arms]


EARLIER_TEMPTATION_KEYS = ("n", "pays", "gain", "joined_n", "joined_pays", "joined_gain", "stakes")


def as_earlier_row(row):
    """The fields the earlier module stored, for an exact comparison at share 0.10."""
    out = {k: v for k, v in row.items() if k not in ("share", "usable", "after")}
    out["temptation"] = {k: row["temptation"][k] for k in EARLIER_TEMPTATION_KEYS}
    return out
