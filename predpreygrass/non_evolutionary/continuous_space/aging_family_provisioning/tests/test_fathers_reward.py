"""The hand-over reward (RESULTS.md, section 16): the setting, the arms and
the check script."""

import numpy as np
import pytest

from predpreygrass.non_evolutionary.continuous_space.aging_family_provisioning import train_kin
from predpreygrass.non_evolutionary.continuous_space.aging_family_provisioning.analysis import fathers_return as fr
from predpreygrass.non_evolutionary.continuous_space.aging_family_provisioning.analysis import fathers_reward_check as check
from predpreygrass.non_evolutionary.continuous_space.aging_family_provisioning.config.config_env import (
    TRAIN_FATHERS,
    TRAIN_FATHERS_REWARD,
    config_env,
)
from predpreygrass.non_evolutionary.continuous_space.aging_family_provisioning.environment import PredPreyGrassContinuous
from predpreygrass.non_evolutionary.continuous_space.aging_family_provisioning.geometry import Vector
from predpreygrass.non_evolutionary.continuous_space.aging_family_provisioning.tests.test_fathers_training import family
from predpreygrass.non_evolutionary.continuous_space.aging_family_provisioning.tests.test_sexes import STOP


def test_the_arms_differ_only_in_the_reward():
    assert {k for k in TRAIN_FATHERS_REWARD if TRAIN_FATHERS_REWARD[k] != TRAIN_FATHERS.get(k)} == {"predator_father_handover_reward"}
    assert TRAIN_FATHERS_REWARD["predator_father_handover_reward"] == 1.0
    assert train_kin.ARMS["reward_treatment"] is TRAIN_FATHERS_REWARD and train_kin.ARMS["reward_reference"] is TRAIN_FATHERS
    assert {arm: train_kin.ITERATIONS[arm] for arm in ("reward_treatment", "reward_reference")} == dict.fromkeys(("reward_treatment", "reward_reference"), check.ITERATIONS) == {"reward_treatment": 1000, "reward_reference": 1000}
    env = PredPreyGrassContinuous(dict(config_env, **TRAIN_FATHERS_REWARD))
    env.reset(seed=0)
    assert env.handover_reward == 1.0
    assert PredPreyGrassContinuous(dict(config_env, **TRAIN_FATHERS)).handover_reward == 0.0


def test_the_reward_needs_carrying_and_a_valid_size():
    for extra in ({"predator_father_handover_reward": 1.0}, {"predator_father_handover_reward": -1.0}):
        with pytest.raises(ValueError):
            PredPreyGrassContinuous({"dependency_duration": 50, "energy_predator_satiation": 0.75, "predator_sexes": True, **extra})


def hand_over(load, mother_energy=None, **extra):
    env, mother, father = family(**extra)
    father.position, father.load = Vector(150.0, 100.0), load
    if mother_energy is not None:
        mother.energy = mother_energy
    rewards = env.step({agent: STOP for agent in env.active})[1]
    (_, recipient, offered, received, _), = env.transfer_log
    return env, mother, father, rewards, received


def test_the_father_is_rewarded_for_what_the_mother_receives():
    # The food can also bring a birth, with its own rewards: compare with the same step without the setting.
    env, mother, father, rewards, received = hand_over(5.0, predator_father_handover_reward=2.0)
    _, _, same_father, without, _ = hand_over(5.0)
    assert received == 5.0 and rewards[father.id] - without[same_father.id] == pytest.approx(10.0)
    assert all(rewards[agent] == without[agent] for agent in rewards if agent != father.id)


def test_no_reward_for_what_she_cannot_hold():
    env, mother, father, rewards, received = hand_over(5.0, mother_energy=23.0, predator_father_handover_reward=1.0)
    _, _, same_father, without, _ = hand_over(5.0, mother_energy=23.0)
    assert 0 < received < 5.0 and rewards[father.id] - without[same_father.id] == pytest.approx(received)


def test_no_reward_in_the_void_or_beyond_the_range():
    env, mother, father, rewards, received = hand_over(5.0, predator_father_handover_reward=1.0, predator_father_provisioning_void=True)
    assert received == 0 and rewards[father.id] == 0
    env, mother, father = family(predator_father_handover_reward=1.0)
    father.load = 5.0  # 400 units from her
    rewards = env.step({agent: STOP for agent in env.active})[1]
    assert father.load == 5.0 and rewards[father.id] == 0 and not env.transfer_log


def row(seed, received, kids, outcome="coexist"):
    return {"seed": seed, "outcome": outcome, "energy_received": received, "energy_handed_over": received, "energy_eaten": 10.0,
            "children": {"all": {"independent": kids}}, "predator_births": kids, "predator_steps": 5, "prey_steps": 5, "physics_steps": 1}


def moves(seed, speed, near=5):
    cells = {f"{band}|{group}": [0, 0.0, 0.0] for band, _, _ in fr.BANDS for group in fr.GROUPS}
    cells["100_to_200|loaded"] = [10, 10 * speed, 0.0]
    cells["100_to_200|unloaded"] = [10, 0.0, 0.0]
    return {"seed": seed, "cells": cells, "male_decisions_with_target": 25, "loaded_decisions": 10, "decisions_within_range": near}


def arm(received, kids, speed, outcome="coexist"):
    return [row(s, received + s % 3, kids + s % 2, outcome) for s in range(40)], [moves(s, speed + 0.001 * (s % 3)) for s in range(40)]


def run(stage, reward, reference):
    return check.verdict(stage, reward[0], reference[0], reward[1], reference[1], np.random.default_rng(0))


def test_the_early_check_kills_only_without_more_food_and_without_a_return():
    assert run("early", arm(100, 5, 0.05), arm(110, 5, 0.05))["verdict"]["kill"]
    assert not run("early", arm(120, 5, 0.05), arm(110, 5, 0.05))["verdict"]["kill"]  # more food arrives
    assert not run("early", arm(100, 5, 0.15), arm(110, 5, 0.05))["verdict"]["kill"]  # loaded fathers head for her
    assert check.KILL_APPROACH_BELOW == 0.12
    near = arm(100, 5, 0.05)
    for moved in near[1]:  # fathers that stay near her: no loaded decision beyond the range
        moved["cells"] = {key: [0, 0.0, 0.0] for key in moved["cells"]}
    undefined = run("early", near, arm(110, 5, 0.05))
    assert undefined["movement"]["reward"]["father_toward_loaded"] is None and not undefined["verdict"]["kill"]


def test_the_end_tests():
    met = run("final", arm(160, 8, 0.3), arm(110, 5, 0.1))
    assert met["verdict"] == {"D0_reward_world_viable": True, "T1_more_food_arrives": True, "T2_more_children": True, "pair_met": True}
    assert met["loaded_fathers_head_for_her_more_than_in_the_reference"]
    assert met["movement"]["reward"]["father_toward_loaded"] == pytest.approx(0.301, abs=1e-3)
    assert met["movement"]["reward"]["share_of_decisions_within_range"] == pytest.approx(0.2)
    small = run("final", arm(125, 8, 0.3), arm(110, 5, 0.1))  # above 0 but under 1.25 times
    assert small["energy_received_difference"]["above_zero"] and not small["verdict"]["T1_more_food_arrives"]
    assert not run("final", arm(160, 5, 0.3), arm(110, 5, 0.1))["verdict"]["T2_more_children"]
    assert not run("final", arm(160, 8, 0.3, "predators_extinct"), arm(110, 5, 0.1))["verdict"]["pair_met"]
    same = run("final", arm(160, 8, 0.1), arm(110, 5, 0.1))
    assert same["verdict"]["pair_met"] and not same["loaded_fathers_head_for_her_more_than_in_the_reference"]
    none_in_reference = run("final", arm(160, 8, 0.3), ([row(s, 0.0, 5 + s % 2) for s in range(40)], arm(0, 5, 0.1)[1]))
    assert none_in_reference["energy_received_ratio"] is None and none_in_reference["verdict"]["T1_more_food_arrives"]
    assert check.FOOD_RATIO == 1.25 and check.VIABLE == 0.75
    assert check.ITERATION == {"early": "iter_000300", "final": "checkpoint"}
    assert check.SEEDS == {"early": list(range(15000, 15100)), "final": list(range(16000, 16200))}
    assert check.RETURN_SEEDS == {"early": list(range(15100, 15150)), "final": list(range(16200, 16300))}
