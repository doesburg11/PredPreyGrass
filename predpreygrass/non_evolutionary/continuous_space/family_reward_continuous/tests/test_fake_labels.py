"""Fake kin labels (SPEC.md section 11, RESULTS.md section 4)."""

import numpy as np
import pytest

from predpreygrass.non_evolutionary.continuous_space.family_reward_continuous.environment import (
    DIRECTIONS,
    GRASS_SIZE,
    SELF_SIZE,
    SLOT_SIZE,
    PredPreyGrassContinuous,
)
from predpreygrass.non_evolutionary.continuous_space.family_reward_continuous.geometry import Vector
from predpreygrass.non_evolutionary.continuous_space.family_reward_continuous.tests.compare import digest, random_actions, snapshot

FAMILIES = {"predator_count": 9, "family_predator_count": 3, "family_observe_kin": True}
BASE_SIZE = SELF_SIZE + SLOT_SIZE * 4 + GRASS_SIZE + 1
STOP = 2 * DIRECTIONS


def make(**settings):
    return PredPreyGrassContinuous(dict(FAMILIES, **settings))


def test_labels_are_the_families_when_off():
    env = make()
    env.reset(seed=0)
    assert [a.label for a in env.predators] == [a.family for a in env.predators] == [0, 0, 0, 1, 1, 1, 2, 2, 2]
    assert all(a.label is None for a in env.prey)


def test_fake_labels_mix_one_founder_of_every_family():
    env = make(family_fake_labels=True)
    env.reset(seed=0)
    assert [a.family for a in env.predators] == [0, 0, 0, 1, 1, 1, 2, 2, 2]
    assert [a.label for a in env.predators] == [0, 1, 2, 1, 2, 0, 2, 0, 1]
    for label in range(3):
        assert sorted(a.family for a in env.predators if a.label == label) == [0, 1, 2]


def test_a_newborn_takes_its_parents_label():
    env = make(family_fake_labels=True)
    env.reset(seed=0)
    parent = env.predators[4]  # family 1, label 2
    parent.energy = 12.5
    env.step({agent: STOP for agent in env.active})
    child = env.predators[-1]
    assert child.parent == parent.id and child.family == 1 and child.label == 2


def test_kin_inputs_show_the_label_not_the_family():
    env = make(family_fake_labels=True)
    env.reset(seed=0)
    watcher = env.predators[0]  # family 0, label 0
    relative = env.predators[1]  # family 0, label 1
    labelled = env.predators[5]  # family 1, label 0
    for animal in env.predators + env.prey:
        animal.position = Vector(700, 700)
    watcher.position = Vector(100, 100)  # heading up (0, -1)
    for seen, flag in ((relative, 0.0), (labelled, 1.0)):
        seen.position = Vector(100, 50)
        values = env._observe(watcher)
        assert values[SELF_SIZE] == 1.0
        assert values[BASE_SIZE] == flag
        seen.position = Vector(700, 700)


def test_fake_labels_change_only_the_kin_inputs():
    """With the same actions the world is the same: positions, energies,
    births, rewards and every input but the kin inputs."""
    envs = [make(family_predator_share=1.0), make(family_predator_share=1.0, family_fake_labels=True)]
    results = [env.reset(seed=7) for env in envs]
    for env in envs:
        for index in (0, 4, 8):
            env.predators[index].energy = 12.5
    rng = np.random.default_rng(7)
    actions = random_actions(rng, results[0][0])
    kin_differs = False
    for _ in range(400):
        (obs, rewards, terms, truncs, _), (obs_1, rewards_1, terms_1, truncs_1, _) = [env.step(dict(actions)) for env in envs]
        assert digest((terms, truncs, rewards, snapshot(envs[0]))) == digest((terms_1, truncs_1, rewards_1, snapshot(envs[1])))
        assert obs.keys() == obs_1.keys()
        for agent in obs:
            assert np.array_equal(obs[agent][:BASE_SIZE], obs_1[agent][:BASE_SIZE])
            kin_differs = kin_differs or not np.array_equal(obs[agent][BASE_SIZE:], obs_1[agent][BASE_SIZE:])
        assert [a.family for a in envs[0].predators] == [a.family for a in envs[1].predators]
        if terms["__all__"] or truncs["__all__"]:
            break
        actions = random_actions(rng, obs, terms, truncs)
    assert kin_differs


@pytest.mark.parametrize(
    "settings",
    [
        {"family_fake_labels": 1},
        {"family_predator_count": 0, "family_observe_kin": False, "family_fake_labels": True},
    ],
)
def test_bad_settings_are_refused(settings):
    with pytest.raises(ValueError):
        make(**settings)


def test_fake_labels_without_kin_inputs_are_allowed():
    """Step 0 plays BE-01, which has no kin inputs, with fake labels."""
    env = make(family_observe_kin=False, family_fake_labels=True)
    obs, _ = env.reset(seed=0)
    assert obs["predator_0"].shape == (BASE_SIZE,)


def test_with_fake_labels_off_the_world_replays_the_code_before_them():
    """The digest of 220 steps of the family world with kin inputs and share
    1, recorded with the environment as committed before fake labels were
    added (b26d56d6), by the same procedure as here."""
    env = make(family_predator_share=1.0)
    obs, _ = env.reset(seed=7)
    for index in (0, 4, 8):
        env.predators[index].energy = 12.5
    rng = np.random.default_rng(7)
    actions = random_actions(rng, obs)
    trace = [digest(obs)]
    for _ in range(600):
        obs, rewards, terms, truncs, _ = env.step(dict(actions))
        trace.append(digest((obs, rewards, terms, truncs, snapshot(env), [a.family for a in env.predators])))
        if terms["__all__"] or truncs["__all__"]:
            break
        actions = random_actions(rng, obs, terms, truncs)
    assert (digest(trace), len(trace)) == ("2785b3a1163d824c", 221)
