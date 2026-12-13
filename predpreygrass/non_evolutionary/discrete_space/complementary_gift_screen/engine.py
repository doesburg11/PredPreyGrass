"""Episodes of the trained two-food world (predator_bands), with single food gifts made from saved states.

One episode without gifts is played; at the registered steps its state is saved. For each drawn giver and one of its
receivers the episode is continued from the saved state with that one gift, and births are compared with the episode without gifts
(a restored state continues exactly as the original, see tests). Nothing in predator_bands is changed; the only
runtime change is a faster comparison of positions, tested to give identical episodes.
"""
from __future__ import annotations

import glob
import json
import os

import numpy as np

from predpreygrass.non_evolutionary.discrete_space.predator_bands import predpreygrass_rllib_env as envmod
from predpreygrass.non_evolutionary.discrete_space.predator_bands.analyze_band_behavior import (
    POLICY_IDS,
    load_modules,
    module_probs,
    policy_of,
)
from predpreygrass.non_evolutionary.discrete_space.predator_bands.paths import RUNS_DIR

# ---- registered settings (PREREG.md) ----
GIFT = 2.0  # units of one food handed over
KEEP = 3.0  # the giver keeps at least this much of that food
REACH = 3  # cells (Chebyshev) between giver and receiver
WIDE_REACH = 5  # reported only
HORIZON = 300  # steps after the gift in which births are counted
PAIRS = 3  # givers drawn per saved state and cell, each with one receiver
WINDOW = (150, 900)  # steps of the episode without gifts in which "how often" is counted
CELLS = {  # food, receiver's store of that food: from (inclusive) to (exclusive)
    "meat_out": ("meat", 0.0, 1.0),
    "meat_short": ("meat", 1.0, 3.0),
    "fruit_out": ("fruit", 0.0, 1.0),
    "fruit_short": ("fruit", 1.0, 3.0),
}
# A swap (reported only, PREREG amendment): one predator has meat to spare and is short of fruit, another the reverse.
# Named by the sex of the one with meat, then of the one with fruit; "mixed" is either of the two middle kinds.
SWAPS = ("any", "male_male", "male_female", "female_male", "mixed", "female_female")
WORLDS = {
    "shared": {"models": {"s42": "PPO_PREDATOR_BANDS_CALIB_F008_MEAT060_SEED42", "s43": "PPO_PREDATOR_BANDS_CALIB_F008_MEAT060_SEED43"},
               "episodes": 400, "saves": (150, 300, 450, 600), "seed0": {"s42": 1_000_000, "s43": 2_000_000}},
    "unshared": {"models": {"s42": "PPO_PREDATOR_BANDS_CALIB_F008_NOSHARE_SEED42"},
                 "episodes": 100, "saves": (100, 200, 300), "seed0": {"s42": 3_000_000}},
}
CHECKPOINT = "checkpoint_000019"


# ---- a faster comparison of two positions (identical results, tested) ----


class _FastNumpy:
    """numpy, except that array_equal compares two (x, y) positions directly. The environment finds the prey, fruit or
    grass on a predator's cell by comparing positions one by one; that took most of the time."""

    def __getattr__(self, name):
        return getattr(np, name)

    @staticmethod
    def array_equal(a, b):
        return a[0] == b[0] and a[1] == b[1]


def use_fast_positions(on=True) -> None:
    envmod.np = _FastNumpy() if on else np


class RecordingEnv(envmod.PredPreyGrass):
    """The environment, with the food predators take in added up and the stores of a predator killed while hunting kept.
    Changes no dynamics and draws no random numbers."""

    def reset(self, *args, **kwargs):
        self.intake = {"meat": 0.0, "fruit": 0.0}
        self.killed_hunting = {}  # predator: (meat, fruit) at the moment it was killed
        return super().reset(*args, **kwargs)

    def _apply_band_share(self, agent, gained, is_fruit):  # called once for every catch and every fruit eaten
        if gained > 0:
            self.intake["fruit" if is_fruit else "meat"] += gained
        return super()._apply_band_share(agent, gained, is_fruit)

    def _resolve_hunting_attempt(self, agent, *args, **kwargs):
        fruit = self.agent_fruit_store[agent]
        meat = self.agent_energies[agent] - fruit
        result = super()._resolve_hunting_attempt(agent, *args, **kwargs)
        if result[0] == "predator_dies":
            self.killed_hunting[agent] = (meat, fruit)
        return result


def world_paths(run_name):
    """(configuration file, checkpoint folder) of a saved run."""
    run = os.path.join(str(RUNS_DIR), run_name)
    trial = sorted(glob.glob(os.path.join(run, "PPO_*/")))[0]
    return os.path.join(run, "run_config.json"), os.path.abspath(os.path.join(trial, CHECKPOINT))


def load_world(run_name):
    """(environment configuration, policy modules) of a saved run."""
    config_path, checkpoint = world_paths(run_name)
    return json.load(open(config_path))["config_env"], load_modules(checkpoint)


# ---- actions ----


def uniform(seed, step, agent) -> float:
    """One random number per episode seed, step and predator: the same in the episode with and without a gift."""
    sex = 1 if "predator_female" in agent else 0
    return np.random.SeedSequence([seed, step, sex, int(agent.rsplit("_", 1)[1])]).generate_state(1)[0] / 2.0**32


def pick(probs, u) -> int:
    return int(min(np.searchsorted(np.cumsum(probs), u, side="right"), len(probs) - 1))


def choose_actions(env, modules, observations, active, seed) -> dict:
    actions = {}
    for pid in POLICY_IDS:
        agents = [a for a in active if policy_of(a) == pid]
        if not agents:
            continue
        rows = module_probs(modules[pid], [observations[a] for a in agents])
        for row, agent in zip(rows, agents):
            actions[agent] = pick(row, uniform(seed, env.current_step, agent))
    return actions


def advance(env, modules, observations, active, seed):
    """One step. Returns (observations, active, done, actions)."""
    actions = choose_actions(env, modules, observations, active, seed)
    observations, _, terminations, truncations, _ = env.step(actions)
    active = [a for a in observations if not terminations.get(a, False) and not truncations.get(a, False)]
    done = bool(terminations.get("__all__") or truncations.get("__all__"))
    return observations, active, done, actions


# ---- stores, givers and receivers ----


def stores(env):
    """ids, positions, meat and fruit of the predators that are alive with both stores above zero."""
    ids = sorted(a for a in env.predator_positions
                 if env.agent_fruit_store[a] > 0 and env.agent_energies[a] - env.agent_fruit_store[a] > 0)
    pos = np.array([env.predator_positions[a] for a in ids], dtype=int).reshape(-1, 2)
    fruit = np.array([env.agent_fruit_store[a] for a in ids], dtype=float)
    meat = np.array([env.agent_energies[a] for a in ids], dtype=float) - fruit
    return ids, pos, meat, fruit


def masks(meat, fruit, cell):
    """(may give, may receive) for a cell."""
    food, low, high = CELLS[cell]
    x = meat if food == "meat" else fruit
    return x >= KEEP + GIFT, (x >= low) & (x < high)


def swap_sides(meat, fruit):
    """(has meat to spare and is short of fruit, has fruit to spare and is short of meat): the two sides of a swap. To
    spare is enough to give 2 and keep 3; short is below 3."""
    return (meat >= KEEP + GIFT) & (fruit < KEEP), (fruit >= KEEP + GIFT) & (meat < KEEP)


def distances(pos):
    if len(pos) == 0:
        return np.zeros((0, 0), dtype=int)
    return np.abs(pos[:, None, :] - pos[None, :, :]).max(axis=2)


def givers(env, cell, reach=REACH) -> dict:
    """{giver: its receivers} of a cell in the present state, both in a fixed order."""
    ids, pos, meat, fruit = stores(env)
    give, need = masks(meat, fruit, cell)
    near = distances(pos) <= reach
    np.fill_diagonal(near, False)
    ok = near & give[:, None] & need[None, :]
    return {ids[i]: [ids[j] for j in np.nonzero(ok[i])[0]] for i in np.nonzero(ok.any(axis=1))[0]}


def count_step(env, tally) -> None:
    """Add the present state to the counts behind "how often"."""
    ids, pos, meat, fruit = stores(env)
    tally["predator_steps"] += len(ids)
    if not ids:
        return
    d = distances(pos)
    for reach, key in ((REACH, "giver_steps"), (WIDE_REACH, "giver_steps_wide")):
        near = d <= reach
        np.fill_diagonal(near, False)
        for cell in CELLS:
            give, need = masks(meat, fruit, cell)
            tally[key][cell] += int((give & (near & need[None, :]).any(axis=1)).sum())
            if reach == REACH:
                tally["receiver_steps"][cell] += int(need.sum())
                tally["receiver_steps_with_giver"][cell] += int((need & (near & give[None, :]).any(axis=1)).sum())
    has_meat, has_fruit = swap_sides(meat, fruit)
    pair = (d <= REACH) & has_meat[:, None] & has_fruit[None, :]  # nobody is on both sides, so never with itself
    female = np.array(["predator_female" in a for a in ids])
    kinds = {"any": pair, "male_male": pair & ~female[:, None] & ~female[None, :],
             "male_female": pair & ~female[:, None] & female[None, :], "female_male": pair & female[:, None] & ~female[None, :],
             "mixed": pair & (female[:, None] != female[None, :]), "female_female": pair & female[:, None] & female[None, :]}
    for kind in SWAPS:  # predators that are part of at least one such pair, on either side
        tally["swap_steps"][kind] += int((kinds[kind].any(axis=1) | kinds[kind].any(axis=0)).sum())


def make_gift(env, giver, receiver, food) -> None:
    for agent, amount in ((giver, -GIFT), (receiver, GIFT)):
        env.agent_energies[agent] += amount
        if food == "fruit":
            env.agent_fruit_store[agent] += amount
        env.grid_world_state[1, *env.agent_positions[agent]] = env.agent_energies[agent]


# ---- the episode without gifts ----


def new_tally() -> dict:
    zero = lambda: {c: 0 for c in CELLS}  # noqa: E731
    return {"predator_steps": 0, "giver_steps": zero(), "giver_steps_wide": zero(), "receiver_steps": zero(),
            "receiver_steps_with_giver": zero(), "swap_steps": {kind: 0 for kind in SWAPS}}


def death_record(env, energy, fruit, action, killed=None):
    """Cause of death and the stores left. A predator that runs out of a store does so on the step's own costs (the
    environment gives a doomed predator nothing more), so its stores are those before the step minus the costs. For a
    predator killed while hunting, `killed` holds its (meat, fruit) at that moment, shares received earlier in the step
    included."""
    for cost in (env.homeostatic_energy_cost_per_step_predator, env._get_movement_energy_cost("predator", action)):
        energy -= cost  # the environment's own two charges, in its order and arithmetic (_debit)
        fruit -= cost * (1.0 - env.diet_meat_cost_share)
    fruit_left, meat_left = fruit, energy - fruit
    if fruit_left <= 0.0:
        return "fruit", max(meat_left, 0.0), 0.0
    if meat_left <= 0.0:
        return "meat", 0.0, max(fruit_left, 0.0)
    if killed is not None:
        meat_left, fruit_left = killed
    return "hunt", meat_left, fruit_left


def play(env, modules, seed, saves, window=WINDOW, prepare=None):
    """One episode without gifts. Returns its record, the saved states {step: (snapshot, active)}, the births
    [(step, father, mother)] and the step at which each predator died. `prepare(env)` changes the start by hand (tests)."""
    observations, _ = env.reset(seed=seed)
    active = list(observations)
    if prepare is not None:
        prepare(env)
        observations = {a: env._get_observation(a) for a in active}
    tally, saved, births, died = new_tally(), {}, [], {}
    deaths = {c: {"n": 0, "meat_left": 0.0, "fruit_left": 0.0} for c in ("fruit", "meat", "hunt")}
    known = set(env.agent_parents)
    while True:
        step = env.current_step
        if window[0] <= step < window[1]:
            count_step(env, tally)
        if step in saves:
            saved[step] = (env.get_state_snapshot(), list(active))
        before = {a: (env.agent_energies[a], env.agent_fruit_store[a]) for a in env.predator_positions}
        observations, active, done, actions = advance(env, modules, observations, active, seed)
        if len(env.agent_parents) != len(known):
            for child in set(env.agent_parents) - known:
                births.append((env.current_step, *env.agent_parents[child]))
            known = set(env.agent_parents)
        for agent, (energy, fruit) in before.items():
            if agent not in env.predator_positions:
                died[agent] = env.current_step
                cause, meat_left, fruit_left = death_record(env, energy, fruit, actions.get(agent, env.noop_action_id),
                                                            env.killed_hunting.get(agent))
                deaths[cause]["n"] += 1
                deaths[cause]["meat_left"] += float(meat_left)
                deaths[cause]["fruit_left"] += float(fruit_left)
        if done:
            break
    record = {"seed": int(seed), "length": int(env.current_step), "tally": tally, "deaths": deaths,
              "intake": {k: float(v) for k, v in env.intake.items()}, "births_total": len(births),
              "males_end": int(env.current_num_predator_male), "females_end": int(env.current_num_predator_female)}
    return record, saved, births, died


def births_between(births, start, end, agent=None) -> int:
    """Births recorded after step `start` up to step `end`; of one parent, or all."""
    return sum(1 for step, male, female in births if start < step <= end and (agent is None or agent in (male, female)))


# ---- the episode continued with one gift ----


def continue_with_gift(env, modules, seed, snapshot, active, giver, receiver, food, horizon=HORIZON):
    """Births of giver, receiver and all predators in the `horizon` steps after the gift, and who is alive at the end."""
    env.restore_state_snapshot(snapshot)
    if giver is not None:
        make_gift(env, giver, receiver, food)
    observations = {a: env._get_observation(a) for a in active}
    active = list(active)
    start = env.current_step
    known = set(env.agent_parents)
    births = []
    for _ in range(horizon):
        observations, active, done, _ = advance(env, modules, observations, active, seed)
        if len(env.agent_parents) != len(known):
            for child in set(env.agent_parents) - known:
                births.append((env.current_step, *env.agent_parents[child]))
            known = set(env.agent_parents)
        if done:
            break
    return {"giver_births": births_between(births, start, start + horizon, giver),
            "receiver_births": births_between(births, start, start + horizon, receiver),
            "all_births": len(births),
            "giver_alive": giver in env.predator_positions, "receiver_alive": receiver in env.predator_positions,
            "steps": env.current_step - start}


def draw(found, rng, n=PAIRS):
    """Up to n givers at random, each with one of its receivers at random."""
    names = list(found)
    if len(names) > n:
        names = [names[i] for i in sorted(rng.choice(len(names), size=n, replace=False))]
    return [(giver, found[giver][int(rng.integers(len(found[giver])))]) for giver in names]


def episode(world, model, index, env, branch_env, modules, prepare=None) -> dict:
    """One registered episode: the episode without gifts, then every drawn gift."""
    spec = WORLDS[world]
    seed = spec["seed0"][model] + index
    record, saved, births, died = play(env, modules, seed, spec["saves"], prepare=prepare)
    record.update({"world": world, "model": model, "index": index, "trials": []})
    for step, (snapshot, active) in saved.items():
        branch_env.restore_state_snapshot(snapshot)
        band, parents = dict(branch_env.agent_band), dict(branch_env.agent_parents)
        ids, _, meat, fruit = stores(branch_env)
        held = {a: (m, f) for a, m, f in zip(ids, meat, fruit)}
        found = {cell: givers(branch_env, cell) for cell in CELLS}  # all from the saved state, before any gift
        end = step + HORIZON
        for c, cell in enumerate(CELLS):
            food = CELLS[cell][0]
            x = 0 if food == "meat" else 1
            drawn = draw(found[cell], np.random.default_rng([seed, step, c]), PAIRS)
            for giver, receiver in drawn:
                gift = continue_with_gift(branch_env, modules, seed, snapshot, active, giver, receiver, food, HORIZON)
                record["trials"].append({
                    "cell": cell, "step": step, "givers": len(found[cell]), "drawn": len(drawn),
                    "giver_female": "predator_female" in giver, "receiver_female": "predator_female" in receiver,
                    "same_band": bool(band.get(giver) == band.get(receiver)),
                    "parent_child": bool(giver in parents.get(receiver, ()) or receiver in parents.get(giver, ())),
                    "giver_store": float(held[giver][x]), "receiver_store": float(held[receiver][x]),
                    "giver_births_gift": gift["giver_births"], "giver_births_none": births_between(births, step, end, giver),
                    "receiver_births_gift": gift["receiver_births"],
                    "receiver_births_none": births_between(births, step, end, receiver),
                    "all_births_gift": gift["all_births"], "all_births_none": births_between(births, step, end),
                    "giver_alive_gift": bool(gift["giver_alive"]), "giver_alive_none": bool(died.get(giver, 10**9) > end),
                    "receiver_alive_gift": bool(gift["receiver_alive"]),
                    "receiver_alive_none": bool(died.get(receiver, 10**9) > end),
                })
    return record
