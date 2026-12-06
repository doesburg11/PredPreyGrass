"""The fathers training world (RESULTS.md, section 14): mate sense, no
steering, the void control, rewards to the father, and the check script."""

import numpy as np
import pytest

from predpreygrass.non_evolutionary.continuous_space.aging_continuous.analysis import fathers_training_check as check
from predpreygrass.non_evolutionary.continuous_space.aging_continuous.config.config_env import (
    TRAIN_FATHERS,
    TRAIN_FATHERS_CONTROL,
    config_env,
)
from predpreygrass.non_evolutionary.continuous_space.aging_continuous.environment import MATE_SIZE, PredPreyGrassContinuous
from predpreygrass.non_evolutionary.continuous_space.aging_continuous.geometry import Vector
from predpreygrass.non_evolutionary.continuous_space.aging_continuous.tests.test_sexes import STOP, stop, world

RULE = dict(
    predator_father_provisioning="father", predator_father_provisioning_keep=12.0, predator_father_provisioning_range=100,
    predator_father_provisioning_carry=True, predator_father_provisioning_steer=False, prey_count=2, dependency_duration=2000,
)


def family(**extra):
    env = world(**dict(RULE, **extra))
    f0, m1, f2, m3 = env.predators
    f0.dependents.append([0, 0, 0, None, m1.id, "female"])
    f0.position, m1.position = Vector(100.0, 100.0), Vector(500.0, 100.0)
    f2.position, m3.position = Vector(100.0, 700.0), Vector(500.0, 700.0)
    env.prey[1].position = Vector(700.0, 400.0)
    return env, f0, m1


def test_the_arms_differ_only_in_the_void_and_the_world_is_built():
    assert {k for k in TRAIN_FATHERS_CONTROL if TRAIN_FATHERS_CONTROL[k] != TRAIN_FATHERS.get(k)} == {"predator_father_provisioning_void"}
    env = PredPreyGrassContinuous(dict(config_env, **TRAIN_FATHERS))
    obs, _ = env.reset(seed=0)
    assert not env.father_steer and env.mate_sense and env.father_reward and not env.father_void
    assert all(o.shape == (env.obs_size,) for o in obs.values())
    plain = PredPreyGrassContinuous(dict(config_env, **dict(TRAIN_FATHERS, predator_mate_sense=False)))
    assert env.obs_size == plain.obs_size + MATE_SIZE


def test_settings_are_checked():
    for extra in ({"predator_mate_sense": True, "predator_sexes": False}, {"predator_father_provisioning_steer": 1},
                  {"predator_father_provisioning_void": True}, {"reproduction_predator_father_reward": True, "predator_sexes": False}):
        with pytest.raises(ValueError):
            PredPreyGrassContinuous({"dependency_duration": 50, "energy_predator_satiation": 0.75, **extra})


def test_without_steering_a_loaded_father_moves_by_his_own_action():
    env, mother, father = family()
    father.load = 5.0
    start = Vector(father.position.x, father.position.y)
    stop(env, 5)
    assert (father.position.x, father.position.y) == (start.x, start.y) and father.load == 5.0 and not env.transfer_log


def test_mate_sense_points_both_ways_and_is_zero_otherwise():
    env, mother, father = family(predator_mate_sense=True)
    father.load = 6.0
    father.position = Vector(400.0, 100.0)
    obs = stop(env)[0]
    him, her = obs[father.id][-MATE_SIZE:], obs[mother.id][-MATE_SIZE:]
    assert him[0] == 1 and him[1] == pytest.approx(6.0 / env.max_energy["predator"]) and him[2] == 1
    assert him[3] == pytest.approx(-0.75) and him[4] == pytest.approx(0.0, abs=1e-6)  # she is 300 to his left
    assert her[0] == 0 and her[1] == 0 and her[2] == 1 and her[3] == pytest.approx(0.75)
    assert him[5] == pytest.approx(her[5]) and 0 < him[5] < 1
    others = [p for p in env.predators if p not in (mother, father)]
    assert all(not obs[o.id][-MATE_SIZE + 2 :].any() for o in others)
    assert all(not obs[p.id][-MATE_SIZE:].any() for p in env.prey)


def test_in_the_void_control_the_load_is_handed_over_but_not_received():
    env, mother, father = family(predator_father_provisioning_void=True)
    father.position, father.load = Vector(150.0, 100.0), 5.0
    before = mother.energy
    stop(env)
    (_, recipient, offered, received, _), = env.transfer_log
    assert recipient == mother.id and offered == 5.0 and received == 0 and father.load == 0 and mother.energy < before


def test_the_father_is_rewarded_at_the_birth_and_at_the_coming_of_age():
    env = world(reproduction_predator_father_reward=True, reproduction_predator_independence_reward=10.0, dependency_duration=3)
    f0, m1, f2, m3 = env.predators
    f0.energy = 13.0
    m1.position = Vector(120.0, 100.0)  # the nearest male
    rewards = env.step({agent: STOP for agent in env.active})[1]
    assert len(f0.dependents) == 1 and rewards[f0.id] == rewards[m1.id] == env.birth_reward["predator"] and rewards[m3.id] == 0
    total = {m1.id: 0.0, f0.id: 0.0, m3.id: 0.0}
    for _ in range(4):
        rewards = env.step({agent: STOP for agent in env.active})[1]
        for agent in total:
            total[agent] += rewards.get(agent, 0.0)
    assert not f0.dependents and total[m1.id] == total[f0.id] == 10.0 and total[m3.id] == 0
    silent = world(reproduction_predator_independence_reward=10.0, dependency_duration=3)
    silent.predators[0].energy = 13.0
    assert silent.step({agent: STOP for agent in silent.active})[1][silent.predators[1].id] == 0


def _row(seed, received, handed, kids, outcome="coexist"):
    return {"seed": seed, "outcome": outcome, "energy_received": received, "energy_handed_over": handed, "energy_offered": handed,
            "children": {"all": {"independent": kids}}, "predator_births": kids, "predator_steps": 5, "prey_steps": 5, "physics_steps": 1}


def test_the_check_script_applies_the_registered_rules():
    rng = lambda: np.random.default_rng(0)
    arm = lambda received, handed, kids: [_row(s, received + s % 3, handed + s % 3, kids + s % 2) for s in range(50)]
    assert check.verdict("early", arm(5, 5, 3), arm(0, 9, 3), rng())["verdict"]["kill"]
    assert not check.verdict("early", arm(20, 20, 3), arm(0, 30, 3), rng())["verdict"]["kill"]  # food arrives
    assert not check.verdict("early", arm(5, 12, 3), arm(0, 9, 3), rng())["verdict"]["kill"]  # more is handed over
    met = check.verdict("final", arm(45, 50, 6), arm(0, 9, 3), rng())["verdict"]
    assert met == {"F1_food_arrives": True, "F2_more_handed_over": True, "F3_more_children": True, "pair_met": True}
    assert not check.verdict("final", arm(38, 50, 6), arm(0, 9, 3), rng())["verdict"]["F1_food_arrives"]
    assert not check.verdict("final", arm(45, 50, 6), arm(0, 50, 3), rng())["verdict"]["F2_more_handed_over"]
    assert not check.verdict("final", arm(45, 50, 3), arm(0, 9, 3), rng())["verdict"]["pair_met"]
    assert check.KILL_BELOW == 15 and check.NEEDED == 40 and check.ITERATION == {"early": "iter_001000", "final": "checkpoint"}


def test_a_son_who_comes_of_age_and_fathers_in_the_same_step_starts_with_reward_zero():
    env = world(reproduction_predator_father_reward=True, dependency_duration=10)
    f0, m1, f2, m3 = env.predators
    f0.dependents.append([10, 0, 0, None, m1.id, "male"])  # comes of age in the next step
    f2.position, f2.energy = Vector(105.0, 100.0), 13.0
    m1.position, m3.position = Vector(500.0, 500.0), Vector(500.0, 600.0)
    _, rewards, *_ = env.step({agent: STOP for agent in env.active})
    son = env.predators[-1]
    assert son.sex == "male" and f2.dependents[0][4] == son.id and rewards[son.id] == 0 and rewards[f2.id] > 0
