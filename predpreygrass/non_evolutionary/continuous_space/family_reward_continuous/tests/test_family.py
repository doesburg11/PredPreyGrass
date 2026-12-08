"""Families, the family share of the birth reward, and kin inputs.

That the module replays the base environment when all of this is off is
tested by test_regression.py.
"""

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

FAMILIES = {"predator_count": 9, "family_predator_count": 3}
STOP = 2 * DIRECTIONS  # speed 0, direction 0


def make(**settings):
    return PredPreyGrassContinuous(dict(FAMILIES, **settings))


def stop_all(env):
    return {agent: STOP for agent in env.active}


def test_off_by_default():
    env = PredPreyGrassContinuous()
    env.reset(seed=0)
    assert all(a.family is None and a.parent is None for a in env.predators + env.prey)


def test_founders_form_equal_families_that_start_together():
    env = make()
    env.reset(seed=3)
    assert [a.family for a in env.predators] == [0, 0, 0, 1, 1, 1, 2, 2, 2]
    assert all(a.family is None for a in env.prey)
    for index, animal in enumerate(env.predators):
        first = env.predators[index - index % 3]
        if animal is not first:
            assert env.torus.distance(animal.position, first.position) == pytest.approx(2 * first.radius)


def test_families_leave_the_other_draws_unchanged():
    """Prey, grass and each family's first founder are where they are
    without families."""
    plain = PredPreyGrassContinuous({"predator_count": 9})
    plain.reset(seed=3)
    env = make()
    env.reset(seed=3)
    before, after = snapshot(plain), snapshot(env)
    for key in ("patches", "centres", "grass_rng", "birth_rng"):
        assert digest(before[key]) == digest(after[key])
    for a, b in zip(plain.prey, env.prey):
        assert (a.position.x, a.position.y) == (b.position.x, b.position.y)
    for index in (0, 3, 6):
        a, b = plain.predators[index], env.predators[index]
        assert (a.position.x, a.position.y) == (b.position.x, b.position.y)


def test_a_newborn_joins_its_parents_family():
    env = make()
    env.reset(seed=0)
    parent = env.predators[4]
    parent.energy = 12.5
    _, _, _, _, infos = env.step(stop_all(env))
    child = env.predators[-1]
    assert child.id == "predator_9" and child.parent == parent.id and child.family == 1
    assert infos[child.id]["born"] and infos[child.id]["family"] == 1


@pytest.mark.parametrize("share", [0.0, 0.5, 1.0])
def test_the_birth_reward_is_split_within_the_family(share):
    env = make(family_predator_share=share)
    env.reset(seed=0)
    parent = env.predators[4]
    parent.energy = 12.5
    _, rewards, _, _, infos = env.step(stop_all(env))
    assert infos[parent.id]["births"] == 1
    portion = share * 10 / 3
    expected = {agent: 0.0 for agent in rewards}  # a caught prey included
    for member in env.predators[3:6]:
        expected[member.id] = portion
    expected[parent.id] = (1 - share) * 10 + portion
    assert rewards == pytest.approx(expected)
    assert sum(rewards.values()) == pytest.approx(10)
    for member in env.predators[3:6]:
        received = infos[member.id].get("family_reward", 0.0)
        assert received == pytest.approx(0.0 if member is parent else portion)


def test_only_living_members_share():
    env = make(family_predator_share=1.0)
    env.reset(seed=0)
    parent, other, starving = env.predators[3:6]
    parent.energy = 12.5
    starving.energy = 1e-9  # starves in the physics step of the birth
    _, rewards, terminateds, _, _ = env.step(stop_all(env))
    assert terminateds[starving.id]
    assert rewards[parent.id] == pytest.approx(5) and rewards[other.id] == pytest.approx(5)
    assert rewards[starving.id] == 0.0


def test_a_newborn_of_the_same_step_gets_no_share():
    env = make(family_predator_share=1.0, action_repeat=1)
    env.reset(seed=0)
    first, second, third = env.predators[3:6]
    first.energy = second.energy = 12.5
    _, rewards, _, _, _ = env.step(stop_all(env))
    assert rewards["predator_9"] == 0.0 and rewards["predator_10"] == 0.0
    # Two births, each split over the three members alive before the step.
    for member in (first, second, third):
        assert rewards[member.id] == pytest.approx(20 / 3)


def test_the_share_changes_rewards_only():
    """The same actions give the same world whatever the share is, and the
    same total reward per decision."""
    envs = [make(family_predator_share=share) for share in (0.0, 1.0)]
    results = [env.reset(seed=7) for env in envs]
    assert digest(results[0][0]) == digest(results[1][0])
    for env in envs:
        # Random predators seldom breed: one per family starts near it.
        for index in (0, 4, 8):
            env.predators[index].energy = 12.5
    rng = np.random.default_rng(7)
    actions = random_actions(rng, results[0][0])
    births = 0
    different = False
    for _ in range(400):
        steps = [env.step(dict(actions)) for env in envs]
        (obs, rewards, terms, truncs, _), (obs_1, rewards_1, terms_1, truncs_1, _) = steps
        assert digest((obs, terms, truncs, snapshot(envs[0]))) == digest((obs_1, terms_1, truncs_1, snapshot(envs[1])))
        predators = [agent for agent in rewards if agent.startswith("predator")]
        assert sum(rewards[a] for a in predators) == pytest.approx(sum(rewards_1[a] for a in predators))
        assert all(rewards[a] == rewards_1[a] for a in rewards if a.startswith("prey"))
        births += sum(rewards[a] for a in predators) / 10
        different = different or any(rewards[a] != rewards_1[a] for a in predators)
        if terms["__all__"] or truncs["__all__"]:
            break
        actions = random_actions(rng, obs, terms, truncs)
    assert births >= 1 and different


def test_kin_inputs():
    base_size = SELF_SIZE + SLOT_SIZE * 4 + GRASS_SIZE + 1
    plain = make()
    env = make(family_observe_kin=True)
    obs_plain, _ = plain.reset(seed=0)
    obs, _ = env.reset(seed=0)
    assert env.obs_size == base_size + 4
    assert env.observation_spaces["predator_0"].shape == (base_size + 4,)
    for agent, values in obs.items():
        assert values.shape == (base_size + 4,) and values.dtype == np.float32
        assert np.array_equal(values[:base_size], obs_plain[agent])
    # predator_0 looks at a family member, then at a predator of another
    # family: the kin input of its one predator slot is 1, then 0.
    watcher, kin, stranger = env.predators[0], env.predators[1], env.predators[3]
    for animal in env.predators + env.prey:
        animal.position = Vector(700, 700)
    watcher.position = Vector(100, 100)  # heading up (0, -1)
    for seen, flag in ((kin, 1.0), (stranger, 0.0)):
        seen.position = Vector(100, 50)
        values = env._observe(watcher)
        assert values[SELF_SIZE] == 1.0  # a predator is seen
        assert values[base_size] == flag
        assert list(values[base_size + 1 :]) == [0.0, 0.0, 0.0]
        seen.position = Vector(700, 700)


@pytest.mark.parametrize(
    "settings",
    [
        {"family_predator_count": -1},
        {"family_predator_count": True},
        {"family_predator_count": 4},  # 9 predators
        {"family_predator_count": 2, "predator_count": 0},
        {"family_predator_share": 1.5},
        {"family_predator_share": -0.1},
        {"family_predator_count": 0, "family_predator_share": 0.5},
        {"family_prey_share": 0.5},
        {"family_observe_kin": 1},
        {"family_predator_count": 0, "family_observe_kin": True},
    ],
)
def test_bad_settings_are_refused(settings):
    with pytest.raises(ValueError):
        make(**settings)


def test_kin_inputs_do_not_match_families_across_species():
    """Family numbers are per species: a prey of family 0 is not kin of a
    predator of family 0."""
    env = make(family_prey_count=2, family_observe_kin=True)
    env.reset(seed=0)
    base_size = SELF_SIZE + SLOT_SIZE * 4 + GRASS_SIZE + 1
    watcher, prey, other = env.predators[0], env.prey[0], env.prey[1]
    assert watcher.family == prey.family == other.family == 0
    for animal in env.predators + env.prey:
        animal.position = Vector(700, 700)
    watcher.position = Vector(100, 100)  # heading up (0, -1)
    prey.position = Vector(100, 50)
    values = env._observe(watcher)
    assert values[SELF_SIZE + SLOT_SIZE] == 1.0  # the prey is seen
    assert list(values[base_size:]) == [0.0, 0.0, 0.0, 0.0]
    # A prey does see its own family: prey head left (-1, 0).
    prey.position = Vector(400, 400)
    other.position = Vector(350, 400)
    values = env._observe(prey)
    assert values[SELF_SIZE + SLOT_SIZE] == 1.0  # the other prey is seen
    assert list(values[base_size:]) == [0.0, 1.0, 0.0, 0.0]


def test_measure_without_families_counts_no_kin():
    from predpreygrass.non_evolutionary.continuous_space.family_reward_continuous.measure_families import sample_positions

    env = PredPreyGrassContinuous()
    env.reset(seed=0)
    samples = sample_positions(env)
    assert len(samples) == 6
    assert all(sample == (False, None, False) for sample in samples)


def test_recorder_counts_every_physics_step_and_samples_on_a_fixed_grid(monkeypatch):
    from predpreygrass.non_evolutionary.continuous_space.family_reward_continuous import measure_families

    env = make()
    env.reset(seed=0)
    recorder = measure_families.Recorder(env)
    sampled_at = []
    original = measure_families.sample_positions

    def spy(world):
        sampled_at.append(world.time_step)
        return original(world)

    monkeypatch.setattr(measure_families, "sample_positions", spy)
    # A birth in the first physics step ends that decision after one step:
    # the newborn counts from that step on, and the samples do not shift.
    env.predators[4].energy = 12.5
    env.step(stop_all(env))
    assert env.time_step == 1 and recorder.predator_steps == 10
    expected = 10
    while env.time_step < 250:
        before, count = env.time_step, len(env.predators)
        env.step(stop_all(env))
        assert len(env.predators) == count  # nobody is born or dies here
        expected += count * (env.time_step - before)
    assert recorder.predator_steps == expected
    assert sampled_at == [100, 200]
    assert recorder.samples == 2 * len(env.predators)
