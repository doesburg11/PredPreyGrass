"""The gift engine: exact continuation from a saved state, the faster position comparison, givers and receivers, the gift,
births and deaths. Random movers stand in for the trained policies; nothing here is a result."""
import copy
import glob
import os

import numpy as np
import pytest
import torch

from predpreygrass.non_evolutionary.discrete_space.complementary_gift_screen import engine
from predpreygrass.non_evolutionary.discrete_space.predator_bands.config_env import config_env as _base
from predpreygrass.non_evolutionary.discrete_space.predator_bands.paths import RUNS_DIR


class Uniform:
    """A policy that picks every action with the same chance."""

    def __init__(self, n):
        self.n = n

    def _forward_inference(self, batch):
        return {"action_dist_inputs": torch.zeros(len(batch["obs"]), self.n)}


def world(**overrides):
    config = copy.deepcopy(_base)
    # a low birth threshold and an even split of the birth cost, so that random movers breed
    config.update({"max_steps": 400, "num_bands": 5, "predator_creation_energy_threshold": 4.0,
                   "predator_birth_cost_share_female": 0.5, "predator_birth_cost_share_male": 0.5,
                   "band_meat_share_rate": 0.6, "band_fruit_share_rate": 0.3, "diet_meat_cost_share": 0.10})
    config.update(overrides)
    env = engine.RecordingEnv(config)
    modules = {pid: Uniform(env.num_actions) for pid in engine.POLICY_IDS}
    return config, env, modules


def state(env):
    return (sorted(env.agent_positions.items()), sorted(env.agent_energies.items()), sorted(env.agent_fruit_store.items()),
            sorted(env.agent_parents.items()), env.current_step, str(env.rng.bit_generator.state))


@pytest.fixture(autouse=True)
def plain_numpy():
    yield
    engine.use_fast_positions(False)


def test_restored_state_continues_exactly():
    config, env, modules = world()
    _, saved, births, _ = engine.play(env, modules, 11, saves=(2, 20, 80))
    assert set(saved) == {2, 20, 80}
    branch = engine.RecordingEnv(config)
    branch.reset(seed=999)
    for start in (2, 20):
        out = engine.continue_with_gift(branch, modules, 11, *saved[start], None, None, "meat", horizon=80 - start)
        branch_state = state(branch)
        env.restore_state_snapshot(saved[80][0])
        assert branch_state == state(env)
        assert out["all_births"] == engine.births_between(births, start, 80)
        assert out["steps"] == 80 - start
    assert engine.births_between(births, 2, 80) > 0  # births do happen in the toy world


def test_fast_positions_give_identical_episodes():
    config, env, modules = world()
    slow = engine.play(env, modules, 5, saves=(40,))
    slow_state = state(env)
    engine.use_fast_positions()
    fast = engine.play(env, modules, 5, saves=(40,))
    assert state(env) == slow_state
    assert slow[0] == fast[0] and slow[2] == fast[2] and slow[3] == fast[3]


def place(env, agent, pos, meat, fruit):
    old = env.agent_positions[agent]
    env.grid_world_state[1, *old] = 0
    env.agent_positions[agent] = env.predator_positions[agent] = pos
    env.agent_energies[agent] = meat + fruit
    env.agent_fruit_store[agent] = fruit
    env.grid_world_state[1, *pos] = meat + fruit


def three(env):
    """Three predators by hand, the rest far away with nothing to give and no need."""
    ids = sorted(env.predator_positions)
    for k, agent in enumerate(ids):
        place(env, agent, (24, k % 25) if k < 25 else (23, k - 25), 4.0, 4.0)
    a, b, c = ids[:3]
    place(env, a, (5, 5), 5.0, 9.0)  # may give meat (5 exactly) and fruit
    place(env, b, (8, 8), 0.5, 2.0)  # meat running out, fruit short; 3 cells from a
    place(env, c, (5, 9), 2.9, 0.99)  # meat short, fruit running out; 4 cells from a
    return a, b, c


def test_givers_and_receivers_by_hand():
    _, env, _ = world()
    env.reset(seed=1)
    a, b, c = three(env)
    assert engine.givers(env, "meat_out") == {a: [b]}
    assert engine.givers(env, "fruit_short") == {a: [b]}
    assert engine.givers(env, "meat_short") == {}  # c is 4 cells away
    assert engine.givers(env, "meat_short", reach=5) == {a: [c]}
    assert engine.givers(env, "fruit_out", reach=5) == {a: [c]}
    env.agent_energies[a] -= 0.01  # meat 4.99: no longer enough to keep 3 after giving 2
    assert engine.givers(env, "meat_out") == {}
    assert engine.givers(env, "fruit_short") == {a: [b]}


def test_how_often_counts_by_hand():
    _, env, _ = world()
    env.reset(seed=1)
    a, b, c = three(env)
    tally = engine.new_tally()
    engine.count_step(env, tally)
    n = len(env.predator_positions)
    assert tally["predator_steps"] == n
    assert tally["giver_steps"] == {"meat_out": 1, "meat_short": 0, "fruit_out": 0, "fruit_short": 1}
    assert tally["giver_steps_wide"] == {"meat_out": 1, "meat_short": 1, "fruit_out": 1, "fruit_short": 1}
    assert tally["receiver_steps"] == {"meat_out": 1, "meat_short": 1, "fruit_out": 1, "fruit_short": 1}
    assert tally["receiver_steps_with_giver"] == {"meat_out": 1, "meat_short": 0, "fruit_out": 0, "fruit_short": 1}
    env.agent_fruit_store[c] = 0.0  # a store at zero: about to die, counts nowhere
    tally = engine.new_tally()
    engine.count_step(env, tally)
    assert tally["predator_steps"] == n - 1 and tally["receiver_steps"]["meat_short"] == 0


def test_swap_counts_by_hand():
    """A swap: one has at least 5 meat and less than 3 fruit, another within 3 cells the reverse."""
    _, env, _ = world()
    env.reset(seed=1)
    for k, agent in enumerate(sorted(env.predator_positions)):
        place(env, agent, (24, k % 25) if k < 25 else (23, k - 25), 4.0, 4.0)
    males = sorted(a for a in env.predator_positions if "predator_male" in a)
    females = sorted(a for a in env.predator_positions if "predator_female" in a)

    def count():
        tally = engine.new_tally()
        engine.count_step(env, tally)
        return tally["swap_steps"]

    none = {kind: 0 for kind in engine.SWAPS}
    assert count() == none
    place(env, males[0], (5, 5), 5.0, 2.99)  # meat to spare (5 exactly), short of fruit
    place(env, females[0], (8, 8), 2.99, 5.0)  # the reverse, 3 cells away
    assert count() == {**none, "any": 2, "male_female": 2, "mixed": 2}
    place(env, females[1], (5, 2), 1.0, 7.0)  # a second female with fruit, 3 cells from the male, 6 from the first female
    assert count() == {**none, "any": 3, "male_female": 3, "mixed": 3}
    place(env, males[1], (8, 11), 9.0, 0.5)  # a second male with meat, 3 cells from the first female only
    assert count() == {**none, "any": 4, "male_female": 4, "mixed": 4}
    place(env, females[2], (1, 5), 6.0, 1.0)  # a female with meat, 4 cells from anyone with fruit: no pair
    assert count() == {**none, "any": 4, "male_female": 4, "mixed": 4}
    place(env, males[2], (2, 8), 0.5, 5.0)  # a male with fruit, 3 cells from her and 3 from the first male
    assert count() == {"any": 6, "male_male": 2, "male_female": 4, "female_male": 2, "mixed": 6, "female_female": 0}
    place(env, males[2], (0, 8), 0.5, 5.0)  # 5 cells from the first male now, still 3 from her
    assert count() == {"any": 6, "male_male": 0, "male_female": 4, "female_male": 2, "mixed": 6, "female_female": 0}
    place(env, females[2], (1, 5), 4.99, 1.0)  # meat just below 5: nothing to spare
    assert count() == {**none, "any": 4, "male_female": 4, "mixed": 4}
    place(env, females[0], (8, 8), 3.0, 5.0)  # meat at 3: not short
    assert count() == {**none, "any": 2, "male_female": 2, "mixed": 2}  # the first male and the second female
    place(env, females[1], (5, 2), 1.0, 0.0)  # a store at zero: counts nowhere
    assert count() == none
    place(env, females[3], (5, 4), 5.0, 1.0)
    place(env, females[4], (5, 6), 1.0, 5.0)  # two females, on either side of the first male
    assert count() == {"any": 3, "male_male": 0, "male_female": 2, "female_male": 0, "mixed": 2, "female_female": 2}


def test_gift_moves_one_food_only():
    _, env, _ = world()
    env.reset(seed=1)
    a, b, _ = three(env)
    total = sum(env.agent_energies.values())
    engine.make_gift(env, a, b, "meat")
    assert (env.agent_energies[a], env.agent_fruit_store[a]) == (12.0, 9.0)  # meat 5 -> 3
    assert (env.agent_energies[b], env.agent_fruit_store[b]) == (4.5, 2.0)  # meat 0.5 -> 2.5
    engine.make_gift(env, a, b, "fruit")
    assert (env.agent_energies[a], env.agent_fruit_store[a]) == (10.0, 7.0)
    assert (env.agent_energies[b], env.agent_fruit_store[b]) == (6.5, 4.0)
    assert sum(env.agent_energies.values()) == pytest.approx(total)
    assert env.grid_world_state[1, 5, 5] == 10.0 and env.grid_world_state[1, 8, 8] == 6.5
    assert env._get_observation(b)[5, 3, 3] == 4.0  # the receiver sees its own fruit store


def test_death_record_by_hand():
    _, env, _ = world()
    move = next(a for a in range(env.num_actions) if a != env.noop_action_id)
    # costs: 0.10 standing, 0.18 moving; a tenth from meat, the rest from fruit
    assert engine.death_record(env, 5.0, 0.16, move) == ("fruit", pytest.approx(4.84 - 0.018), 0.0)
    cause, meat, fruit = engine.death_record(env, 5.0, 0.16, env.noop_action_id)
    assert (cause, meat, fruit) == ("hunt", pytest.approx(4.83), pytest.approx(0.07))
    assert engine.death_record(env, 3.005, 3.0, env.noop_action_id) == ("meat", 0.0, pytest.approx(2.91))
    # killed while hunting: the stores kept at that moment count, a share received earlier in the step included
    assert engine.death_record(env, 5.0, 0.16, env.noop_action_id, killed=(6.0, 0.5)) == ("hunt", 6.0, 0.5)
    assert engine.death_record(env, 5.0, 0.16, move, killed=(6.0, 0.5))[0] == "fruit"  # it ran out before it could hunt


def test_stores_of_a_predator_killed_while_hunting_are_kept():
    _, env, _ = world()
    env.reset(seed=1)
    a, b, _ = three(env)
    prey = next(iter(env.prey_positions))
    before = str(env.rng.bit_generator.state)
    plain = engine.envmod.PredPreyGrass(world()[0])
    plain.reset(seed=1)
    outcome = env._resolve_hunting_attempt(b, env.agent_positions[b], prey, 0.0, 0.0, {}, {}, {}, {})
    assert outcome[0] == "failure" and env.killed_hunting == {}
    plain.rng.random()
    assert str(env.rng.bit_generator.state) == str(plain.rng.bit_generator.state) != before  # one draw, as without recording
    outcome = env._resolve_hunting_attempt(a, env.agent_positions[a], prey, 0.0, 1.0, {}, {}, {}, {})
    assert outcome[0] == "predator_dies" and env.killed_hunting == {a: (5.0, 9.0)} and a not in env.predator_positions


def test_a_gift_can_put_off_the_end_of_the_episode(monkeypatch):
    """Without the gift every female runs out of fruit in the first step and the episode ends; the receiver of 2 fruit lives
    on. The two episodes are then counted over different lengths."""
    config, env, modules = world()
    monkeypatch.setattr(engine, "HORIZON", 6)
    monkeypatch.setattr(engine, "PAIRS", 50)
    monkeypatch.setitem(engine.WORLDS, "toy", {"models": {"m": None}, "episodes": 1, "saves": (0,), "seed0": {"m": 70}})
    chosen = {}

    def prepare(e):
        females = sorted(a for a in e.predator_positions if "predator_female" in a)
        males = sorted(a for a in e.predator_positions if "predator_male" in a)
        for k, agent in enumerate(males + females):
            place(e, agent, (24, k) if k < 25 else (23, k - 25), 4.0, 4.0)  # far away, nobody with fruit to spare
        for agent in females:
            e.agent_energies[agent], e.agent_fruit_store[agent] = 4.05, 0.05  # gone after the first step's costs
            e.grid_world_state[1, *e.agent_positions[agent]] = 4.05
        chosen.update(giver=males[0], receiver=females[0])
        place(e, males[0], (5, 5), 4.0, 9.0)
        place(e, females[0], (7, 7), 4.0, 0.05)

    branch = engine.RecordingEnv(config)
    branch.reset(seed=0)
    record = engine.episode("toy", "m", 0, env, branch, modules, prepare=prepare)
    assert record["length"] == 1 and record["females_end"] == 0
    assert record["deaths"]["fruit"]["n"] == 15 and record["deaths"]["fruit"]["meat_left"] > 15 * 3.9
    fruit = [t for t in record["trials"] if t["cell"] == "fruit_out"]
    assert len(fruit) == 1 and fruit[0]["givers"] == 1 and fruit[0]["drawn"] == 1
    assert not fruit[0]["receiver_alive_none"] and fruit[0]["receiver_alive_gift"]
    assert fruit[0]["giver_alive_none"] and fruit[0]["giver_alive_gift"]  # alive when its episode ended
    assert fruit[0]["all_births_none"] == 0 and fruit[0]["receiver_births_none"] == 0
    out = engine.continue_with_gift(branch, modules, 70, *_saved_start(env, modules, prepare), chosen["giver"], chosen["receiver"], "fruit", 6)
    assert out["steps"] == 6 and out["receiver_alive"]
    none = engine.continue_with_gift(branch, modules, 70, *_saved_start(env, modules, prepare), None, None, "fruit", 6)
    assert none["steps"] == 1


def _saved_start(env, modules, prepare):
    return engine.play(env, modules, 70, saves=(0,), prepare=prepare)[1][0]


def test_births_between():
    births = [(21, "m1", "f1"), (25, "m1", "f2"), (80, "m2", "f1"), (81, "m1", "f1")]
    assert engine.births_between(births, 20, 80) == 3
    assert engine.births_between(births, 20, 80, "m1") == 2
    assert engine.births_between(births, 20, 80, "f1") == 2
    assert engine.births_between(births, 21, 80, "m1") == 1
    assert engine.births_between(births, 20, 80, "f3") == 0


def test_draw_and_random_numbers():
    found = {f"g{i}": [f"r{i}a", f"r{i}b"] for i in range(7)}
    drawn = engine.draw(found, np.random.default_rng([3, 150, 0]))
    assert len(drawn) == 3 and len({g for g, _ in drawn}) == 3
    assert all(r in found[g] for g, r in drawn)
    assert drawn == engine.draw(found, np.random.default_rng([3, 150, 0]))
    assert engine.draw({"g": ["r"]}, np.random.default_rng(0)) == [("g", "r")]
    assert engine.draw({}, np.random.default_rng(0)) == []
    picks = [g for seed in range(2000) for g, _ in engine.draw(found, np.random.default_rng(seed))]
    assert min(picks.count(g) for g in found) > 0.8 * 2000 * 3 / 7  # every giver about equally often
    u = [engine.uniform(7, s, "predator_female_12") for s in range(2000)]
    assert 0 <= min(u) and max(u) < 1 and abs(np.mean(u) - 0.5) < 0.03
    assert engine.uniform(7, 3, "predator_female_12") != engine.uniform(7, 3, "predator_male_12")
    assert engine.uniform(7, 3, "predator_male_12") == engine.uniform(7, 3, "predator_male_12")
    assert [engine.pick([0.2, 0.3, 0.5], x) for x in (0.0, 0.19, 0.2, 0.49, 0.5, 0.999)] == [0, 0, 1, 1, 2, 2]


def test_a_gift_of_nothing_changes_nothing(monkeypatch):
    """With the amount set to zero every continued episode must equal the episode without gifts."""
    config, env, modules = world()
    monkeypatch.setattr(engine, "GIFT", 0.0)
    monkeypatch.setattr(engine, "KEEP", 1.0)
    monkeypatch.setattr(engine, "CELLS", {"meat_any": ("meat", 0.0, 99.0), "fruit_any": ("fruit", 0.0, 99.0)})
    monkeypatch.setitem(engine.WORLDS, "toy", {"models": {"m": None}, "episodes": 1, "saves": (10, 40), "seed0": {"m": 50}})
    branch = engine.RecordingEnv(config)
    branch.reset(seed=0)
    record = engine.episode("toy", "m", 0, env, branch, modules)
    trials = record["trials"]
    assert len(trials) >= 6 and {t["cell"] for t in trials} == {"meat_any", "fruit_any"}
    for t in trials:
        assert t["giver_births_gift"] == t["giver_births_none"] and t["receiver_births_gift"] == t["receiver_births_none"]
        assert t["all_births_gift"] == t["all_births_none"]
        assert t["giver_alive_gift"] == t["giver_alive_none"] and t["receiver_alive_gift"] == t["receiver_alive_none"]
        assert t["drawn"] == min(3, t["givers"]) and t["giver_store"] >= 1.0
    assert sum(t["all_births_none"] for t in trials) > 0  # births do happen in the toy world
    assert record["intake"]["fruit"] > 0 and record["tally"]["predator_steps"] > 0


def test_a_real_gift_reaches_the_receiver(monkeypatch):
    config, env, modules = world()
    env.reset(seed=1)
    a, b, _ = three(env)
    snapshot, active = env.get_state_snapshot(), sorted(env.predator_positions)
    branch = engine.RecordingEnv(config)
    branch.reset(seed=0)
    seen = {}
    real = engine.advance

    def spy(e, *args):
        seen.setdefault("stores", (e.agent_energies[a], e.agent_fruit_store[a], e.agent_energies[b], e.agent_fruit_store[b]))
        return real(e, *args)

    monkeypatch.setattr(engine, "advance", spy)
    engine.continue_with_gift(branch, modules, 1, snapshot, active, a, b, "meat", horizon=3)
    assert seen["stores"] == (12.0, 9.0, 4.5, 2.0)
    assert env.agent_energies[a] == 14.0  # the saved world itself is untouched


CHECKPOINT = glob.glob(os.path.join(str(RUNS_DIR), engine.WORLDS["shared"]["models"]["s42"], "PPO_*", engine.CHECKPOINT))


@pytest.mark.skipif(not CHECKPOINT, reason="the trained models are local files")
def test_trained_world_continues_exactly_and_fast_positions_agree():
    config, modules = engine.load_world(engine.WORLDS["shared"]["models"]["s42"])
    env, branch = engine.RecordingEnv(config), engine.RecordingEnv(config)
    slow = engine.play(env, modules, 123, saves=(30, 90), window=(0, 0))
    branch.reset(seed=0)
    engine.continue_with_gift(branch, modules, 123, *slow[1][30], None, None, "meat", horizon=60)
    after = state(branch)
    branch.restore_state_snapshot(slow[1][90][0])
    assert after == state(branch)
    end = state(env)
    engine.use_fast_positions()
    fast = engine.play(env, modules, 123, saves=(30, 90), window=(0, 0))
    assert state(env) == end and slow[2] == fast[2] and slow[3] == fast[3]
