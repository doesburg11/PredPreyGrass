"""The training world: kin sense, the reward at a child's coming of age,
and the control in which gifts are lost."""

import math

import numpy as np
import pytest

from predpreygrass.non_evolutionary.continuous_space.aging_family_provisioning.config.config_env import TRAIN_KIN, TRAIN_KIN_CONTROL
from predpreygrass.non_evolutionary.continuous_space.aging_family_provisioning.environment import KIN_SIZE, PredPreyGrassContinuous
from predpreygrass.non_evolutionary.continuous_space.aging_family_provisioning.geometry import Vector

STOP = 47


def world(**extra):
    config = {
        "predator_count": 3,
        "prey_count": 1,
        "dependency_duration": 50,
        "aging_predator_maturity_age": 10,
        "aging_predator_fertility_decline_start": 500,
        "aging_predator_fertility_end": 1000,
        "predator_kin_sense": True,
    }
    config.update(extra)
    env = PredPreyGrassContinuous(config)
    env.reset(seed=0)
    env.action_repeat = 1
    granny, parent, stranger = env.predators
    granny.position, parent.position, stranger.position = Vector(100.0, 100.0), Vector(700.0, 180.0), Vector(300.0, 400.0)
    env.prey[0].position = Vector(400.0, 600.0)
    for animal in env.predators:
        animal.velocity = Vector(0.0, 0.0)
        animal.energy = 8.0
    granny.age, parent.age, stranger.age = 2000, 750, 2000
    parent.ancestors = frozenset({granny.id})
    return env, granny, parent, stranger


def test_kin_inputs():
    env, granny, parent, stranger = world()
    assert env.obs_size == 33 + KIN_SIZE and env.observation_spaces[granny.id].shape == (38,)
    obs = env._observations()
    assert all(o.shape == (38,) and o.dtype == np.float32 for o in obs.values())
    # The old one's target is its descendant, across the border: 200 left, 80 down.
    assert obs[granny.id][-5:] == pytest.approx([0.0, 1.0, -200 / 400, 80 / 400, math.hypot(200, 80) / (math.hypot(800, 800) / 2)])
    # The descendant (declining: half fertile) sees its post-fertile ancestor.
    assert obs[parent.id][-5:] == pytest.approx([0.5, 1.0, 0.5, -0.2, math.hypot(200, 80) / (math.hypot(800, 800) / 2)])
    # No kin: only the fertility; prey: zeros.
    assert list(obs[stranger.id][-5:]) == [0.0, 0.0, 0.0, 0.0, 0.0]
    assert list(obs[env.prey[0].id][-5:]) == [0.0] * 5
    # The first 33 inputs are those of the world without kin sense.
    plain, *_ = world(predator_kin_sense=False)
    for animal in plain.predators:
        assert np.array_equal(plain._observations()[animal.id], obs[animal.id][:33])


def test_a_post_fertile_descendant_or_a_fertile_ancestor_is_no_target():
    env, granny, parent, _ = world()
    parent.age = 2000  # post-fertile itself
    assert env._kin_target(granny) is None and env._kin_target(parent) is None
    parent.age, granny.age = 100, 100  # both fertile
    assert env._kin_target(granny) is None and env._kin_target(parent) is None


def test_a_childs_coming_of_age_rewards_parent_and_grandparent():
    env, granny, parent, stranger = world(reproduction_predator_independence_reward=10.0)
    parent.dependents = [[49, 0, 0, None]]
    stranger.dependents = [[49, 0, 0, None]]
    _, rewards, _, _, _ = env.step({agent: STOP for agent in env.active})
    assert rewards[parent.id] == 10.0 and rewards[granny.id] == 5.0 and rewards[stranger.id] == 10.0
    child = env.predators[3]
    assert rewards[child.id] == 0.0 and child.ancestors == {granny.id, parent.id}
    # A great-grandchild: its parent and grandparent only.
    child.dependents = [[49, 0, 0, None]]
    _, rewards, _, _, _ = env.step({agent: STOP for agent in env.active})
    assert rewards[child.id] == 10.0 and rewards[parent.id] == 5.0 and rewards[granny.id] == 0.0


def test_without_the_setting_only_births_are_rewarded():
    env, granny, parent, _ = world()
    parent.dependents = [[49, 0, 0, None]]
    _, rewards, _, _, _ = env.step({agent: STOP for agent in env.active})
    assert rewards[parent.id] == 0.0 and rewards[granny.id] == 0.0
    parent.energy, parent.age = 13.0, 100  # fully fertile
    _, rewards, _, _, _ = env.step({agent: STOP for agent in env.active})
    assert rewards[parent.id] == 10.0


@pytest.mark.parametrize("void, received", [(False, 3.0), (True, 0.0)])
def test_in_the_control_the_gift_is_lost(void, received):
    env, granny, parent, _ = world(
        energy_predator_satiation=0.75,
        aging_predator_provisioning="descendant",
        aging_predator_provisioning_keep=12.0,
        aging_predator_provisioning_range=100,
        aging_predator_provisioning_void=void,
    )
    prey = env.prey[0]
    parent.position, prey.position = Vector(150.0, 100.0), Vector(90.0, 100.0)
    granny.energy, prey.energy = 11.0, 8.0  # a catch is worth 4.0: 1.0 to keep
    env.step({agent: STOP for agent in env.active})
    rest = env.resting_cost["predator"]
    assert granny.energy == pytest.approx(12.0 - rest)
    assert parent.energy == pytest.approx(8.0 + received - rest)
    assert env.transfer_log == [(granny.id, parent.id, pytest.approx(3.0), pytest.approx(received), 0)]


def test_distances_of_the_old_to_their_kin_are_recorded():
    env, granny, parent, stranger = world()
    env.time_step = 99
    env.step({agent: STOP for agent in env.active})
    assert sorted(env.elder_log) == [(100, granny.id, pytest.approx(math.hypot(200, 80))), (100, stranger.id, None)]


def test_the_two_arms_differ_only_in_the_lost_gift():
    assert {key for key in TRAIN_KIN_CONTROL if TRAIN_KIN_CONTROL[key] != TRAIN_KIN.get(key)} == {"aging_predator_provisioning_void"}
    assert TRAIN_KIN["aging_predator_provisioning_range"] == 100 and TRAIN_KIN["predator_kin_sense"]


@pytest.mark.parametrize(
    "setting",
    [
        {"aging_predator_provisioning_void": True},  # needs provisioning
        {"reproduction_predator_independence_reward": 10.0},  # needs dependent children
        {"predator_kin_sense": 1},
    ],
)
def test_invalid_training_settings_are_rejected(setting):
    with pytest.raises(ValueError):
        PredPreyGrassContinuous(setting)


def test_the_training_world_runs_with_random_actions():
    from predpreygrass.non_evolutionary.continuous_space.aging_family_provisioning.config.config_env import config_env

    env = PredPreyGrassContinuous(dict(config_env, **TRAIN_KIN))
    rng = np.random.default_rng(0)
    obs, _ = env.reset(seed=0)
    for _ in range(400):
        obs, rewards, terms, truncs, _ = env.step({agent: int(rng.integers(48)) for agent in env.active})
        assert all(o.shape == (38,) and np.all(np.abs(o) <= 1) for o in obs.values())
        if terms["__all__"] or truncs["__all__"]:
            break
    assert env.elder_log


def rows(episodes, with_kin, near, received=0.0):
    return [
        {
            "elders": [with_kin + 5, with_kin, near],
            "energy_received": received,
            "energy_offered": received,
            "outcome": "coexist",
            "children": {"all": {"independent": 3}},
            "predator_births": 5,
            "predator_steps": 10,
            "prey_steps": 20,
            "physics_steps": 2,
        }
        for _ in range(episodes)
    ]


def test_the_halfway_kill_rule_needs_both_conditions():
    from predpreygrass.non_evolutionary.continuous_space.aging_family_provisioning.analysis.kin_training_check import verdict

    rng = np.random.default_rng(0)
    kill = lambda t, c: verdict("halfway", t, c, rng)["verdict"]["kill"]  # noqa: E731
    assert kill(rows(10, 20, 2, received=7.9), rows(10, 20, 2))  # little food, not nearer
    assert not kill(rows(10, 20, 3, received=7.9), rows(10, 20, 2))  # nearer
    assert not kill(rows(10, 20, 2, received=8.0), rows(10, 20, 2))  # enough food
    assert kill(rows(10, 0, 0, received=0.0), rows(10, 20, 2))  # no old predator with kin at all


def test_the_end_tests_of_a_pair():
    from predpreygrass.non_evolutionary.continuous_space.aging_family_provisioning.analysis.kin_training_check import verdict

    rng = np.random.default_rng(0)
    end = lambda t, c: verdict("final", t, c, rng)["verdict"]  # noqa: E731
    assert end(rows(50, 20, 8, received=15.0), rows(50, 20, 2))["pair_met"]
    assert not end(rows(50, 20, 8, received=14.9), rows(50, 20, 2))["T2_food_arrives"]
    assert not end(rows(50, 20, 2, received=20.0), rows(50, 20, 2))["T1_nearer_to_kin"]
    assert not end(rows(50, 0, 0, received=20.0), rows(50, 20, 2))["pair_met"]


def test_t1_needs_enough_samples_and_counts_empty_resamples_as_worst():
    from predpreygrass.non_evolutionary.continuous_space.aging_family_provisioning.analysis.kin_training_check import near_difference

    rng = np.random.default_rng(0)
    # One informative episode per arm: a clear difference, far too little evidence.
    sparse_t = rows(1, 300, 300) + rows(199, 0, 0)
    sparse_c = rows(1, 300, 0) + rows(199, 0, 0)
    result = near_difference(sparse_t, sparse_c, rng)
    assert result["difference"] == 1.0 and result["undefined_resamples"] > 0 and not result["above_zero"]
    # Plenty of episodes but under 200 samples in an arm.
    assert not near_difference(rows(50, 3, 3), rows(50, 20, 2), rng)["above_zero"]
    assert near_difference(rows(50, 4, 4), rows(50, 20, 2), rng)["above_zero"]
