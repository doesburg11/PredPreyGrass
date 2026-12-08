"""The give action (SPEC.md, section 11)."""

import numpy as np
import pytest

from predpreygrass.non_evolutionary.continuous_space.family_reward_continuous.environment import (
    MOVES,
    PredPreyGrassContinuous,
)
from predpreygrass.non_evolutionary.continuous_space.family_reward_continuous.geometry import Vector
from predpreygrass.non_evolutionary.continuous_space.family_reward_continuous.tests.compare import digest, random_actions, snapshot

# Predators are placed more than 32 units apart: nearer they bump, and
# moving costs energy.
WORLD = {"predator_count": 9, "family_predator_count": 3, "give_predator": True, "action_repeat": 1}
STOP = MOVES - 1  # speed 0
GIVE = MOVES + STOP  # speed 0, and give
COST = 0.25 * 0.15 / 8  # a resting predator's cost per physics step


def make(**settings):
    env = PredPreyGrassContinuous(dict(WORLD, **settings))
    env.reset(seed=0)
    # Everyone far apart and at rest (so that a step costs COST); the tests
    # bring together whom they need.
    for index, animal in enumerate(env.predators):
        animal.position = Vector(60 + 80 * index, 100)
    for index, animal in enumerate(env.prey):
        animal.position = Vector(60 + 80 * index, 600)
    for animal in env.predators + env.prey:
        animal.velocity = Vector(0, 0)
    return env


def step(env, givers=()):
    names = {animal.id for animal in givers}
    return env.step({agent: GIVE if agent in names else STOP for agent in env.active})


def test_action_spaces():
    env = make()
    assert env.action_spaces["predator_0"].n == 2 * MOVES and env.action_spaces["prey_0"].n == MOVES
    plain = PredPreyGrassContinuous()
    assert plain.action_spaces["predator_0"].n == MOVES
    with pytest.raises(ValueError):
        plain.reset(seed=0)
        plain.step({agent: MOVES for agent in plain.active})  # no give action there
    with pytest.raises(ValueError):
        env.step({agent: MOVES for agent in env.active})  # prey cannot give


def test_a_gift_goes_to_the_nearest_family_member_in_range():
    env = make()
    giver, near, far = env.predators[0:3]
    stranger = env.predators[3]
    giver.energy = 8.0
    giver.position = Vector(400, 300)
    stranger.position = Vector(436, 300)  # nearer, but not family
    near.position = Vector(400, 340)
    far.position = Vector(400, 255)
    _, rewards, _, _, infos = step(env, [giver])
    assert giver.energy == pytest.approx(8.0 - COST - 0.25)
    assert near.energy == pytest.approx(5.0 - COST + 0.25)
    assert far.energy == pytest.approx(5.0 - COST) and stranger.energy == pytest.approx(5.0 - COST)
    assert infos[giver.id]["given"] == pytest.approx(0.25) and infos[near.id]["received"] == pytest.approx(0.25)
    assert infos[giver.id]["energy"] == giver.energy and infos[near.id]["energy"] == near.energy
    assert "given" not in infos[far.id] and "received" not in infos[far.id]
    assert env.energy_given == pytest.approx(0.25) and env.gifts == 1
    assert all(reward == 0.0 for reward in rewards.values())  # giving is not rewarded itself


def test_the_give_part_does_not_change_the_move():
    plain, giving = make(), make()
    for env in (plain, giving):
        env.predators[0].energy = 8.0
    rng = np.random.default_rng(1)
    moves = {agent: int(rng.integers(MOVES)) for agent in plain.active}
    plain.step(moves)
    # Nobody of its family is in range: only the move counts.
    giving.step({agent: move + (MOVES if agent.startswith("predator") else 0) for agent, move in moves.items()})
    assert digest(snapshot(plain)) == digest(snapshot(giving))
    assert giving.energy_given == 0.0 and giving.gifts == 0


def test_without_give_actions_the_world_is_that_without_the_give_action():
    """Several decisions of random moves: results, infos and the full state
    are those of the same world with give_predator off."""
    settings = {"predator_count": 9, "family_predator_count": 3, "family_predator_share": 0.5, "family_observe_kin": True}
    plain = PredPreyGrassContinuous(settings)
    giving = PredPreyGrassContinuous(dict(settings, give_predator=True))
    first, second = plain.reset(seed=11), giving.reset(seed=11)
    assert digest((first, snapshot(plain))) == digest((second, snapshot(giving)))
    for env in (plain, giving):
        for index in (0, 4, 8):
            env.predators[index].energy = 12.5  # births, and energy to give
    rng = np.random.default_rng(11)
    actions = random_actions(rng, first[0])
    for _ in range(300):
        first, second = plain.step(dict(actions)), giving.step(dict(actions))
        assert digest((first, snapshot(plain))) == digest((second, snapshot(giving)))
        if first[2]["__all__"] or first[3]["__all__"]:
            break
        actions = random_actions(rng, first[0], first[2], first[3])
    assert plain.births["predator"] >= 3 and giving.energy_given == 0.0


def test_two_givers_are_served_in_list_order_and_counters_reset():
    env = make(reproduction_max_predators=9)
    first, second, receiver = env.predators[0:3]
    receiver.position = Vector(400, 300)
    first.position, second.position = Vector(400, 340), Vector(400, 260)  # 80 apart: only the receiver is in range
    first.energy = second.energy = 8.0
    receiver.energy = 23.7 + COST  # room for 0.3 after this step's cost
    step(env, [second, first])
    # The earlier in the predator list gives its full offer, the later what still fits.
    assert first.energy == pytest.approx(8.0 - COST - 0.25) and second.energy == pytest.approx(8.0 - COST - 0.05)
    assert receiver.energy == pytest.approx(24.0)
    assert env.energy_given == pytest.approx(0.3) and env.gifts == 2
    env.reset(seed=0)
    assert env.energy_given == 0.0 and env.gifts == 0


def test_nothing_is_given_without_the_action_or_out_of_range():
    env = make()
    giver, member = env.predators[0:2]
    giver.energy = 8.0
    giver.position, member.position = Vector(400, 300), Vector(400, 340)
    step(env)  # in range, but no give action
    assert env.energy_given == 0.0
    member.position = Vector(400, 351)  # 51 units: out of range
    step(env, [giver])
    assert env.energy_given == 0.0 and giver.energy == pytest.approx(8.0 - 2 * COST)
    member.position = Vector(400, 350)  # 50 units: in range
    step(env, [giver])
    assert env.energy_given == pytest.approx(0.25)


def test_range_wraps_around_the_arena():
    env = make()
    giver, member = env.predators[0:2]
    giver.energy = 8.0
    giver.position, member.position = Vector(400, 10), Vector(400, 790)
    step(env, [giver])
    assert env.energy_given == pytest.approx(0.25)


def test_a_giver_keeps_the_keep_level():
    env = make()
    giver, member = env.predators[0:2]
    giver.position, member.position = Vector(400, 300), Vector(400, 340)
    giver.energy = 5.1 + COST  # 0.1 above the keep level after this step's cost
    step(env, [giver])
    assert giver.energy == pytest.approx(5.0) and env.energy_given == pytest.approx(0.1)
    step(env, [giver])  # now below the keep level
    assert env.energy_given == pytest.approx(0.1) and env.gifts == 1


def test_a_full_member_is_passed_over_and_no_more_is_given_than_fits():
    env = make(reproduction_max_predators=9)  # no births: members can fill up
    giver, full, other = env.predators[0:3]
    giver.position = Vector(400, 300)
    full.position, other.position = Vector(400, 335), Vector(400, 255)  # 35 and 45 units away
    giver.energy = 8.0
    full.energy = 24.0 + COST  # full after this step's cost
    other.energy = 23.9 + COST  # room for 0.1
    step(env, [giver])
    assert full.energy == pytest.approx(24.0) and other.energy == pytest.approx(24.0)
    assert giver.energy == pytest.approx(8.0 - COST - 0.1) and env.energy_given == pytest.approx(0.1)
    step(env, [giver])  # the first has room again (its cost of this step)
    assert env.energy_given == pytest.approx(0.1 + COST)


def test_a_gift_is_not_passed_on_in_the_same_step():
    env = make()
    first, second, third = env.predators[0:3]
    first.position, second.position, third.position = Vector(400, 300), Vector(400, 340), Vector(400, 380)
    first.energy = 8.0
    second.energy = 5.0 + COST  # at the keep level after this step's cost
    third.energy = 6.0
    step(env, [first, second])
    # second received from first, but had nothing to spare itself.
    assert second.energy == pytest.approx(5.25) and third.energy == pytest.approx(6.0 - COST)
    assert env.gifts == 1


def test_a_gift_can_bring_a_birth_in_the_same_step_and_none_reaches_the_dead():
    env = make(family_predator_share=1.0)
    giver, member, starving = env.predators[0:3]
    giver.position, member.position, starving.position = Vector(400, 300), Vector(400, 345), Vector(436, 300)
    giver.energy = 8.0
    member.energy = 11.8 + COST
    starving.energy = COST / 2  # starves in this step, before gifts
    _, rewards, terminateds, _, infos = step(env, [giver])
    assert terminateds[starving.id] and "received" not in infos[starving.id]
    assert infos[member.id]["births"] == 1 and member.energy == pytest.approx(11.8 + 0.25 - 5.0)
    assert rewards[giver.id] == pytest.approx(5.0) and rewards[member.id] == pytest.approx(5.0)


def test_gifts_add_up_over_a_decision():
    env = make(action_repeat=8)
    giver, member = env.predators[0:2]
    giver.energy = 8.0
    giver.position, member.position = Vector(400, 300), Vector(400, 340)
    _, _, _, _, infos = step(env, [giver])
    assert env.time_step == 8 and env.gifts == 8
    assert infos[giver.id]["given"] == pytest.approx(2.0) and infos[member.id]["received"] == pytest.approx(2.0)
    assert giver.energy == pytest.approx(8.0 - 8 * COST - 2.0)


def test_energy_is_conserved_by_gifts():
    """Random play: what is given is what is received, and nobody ends
    above the maximum."""
    env = PredPreyGrassContinuous(dict(WORLD, action_repeat=8))
    obs, _ = env.reset(seed=5)
    rng = np.random.default_rng(5)
    given = received = 0.0
    for _ in range(300):
        actions = {agent: int(rng.integers(env.action_spaces[agent].n)) for agent in sorted(env.active)}
        obs, _, terms, truncs, infos = env.step(actions)
        for agent, info in infos.items():
            given += info.get("given", 0.0)
            received += info.get("received", 0.0)
        assert all(animal.energy <= 24.0 for animal in env.predators)
        if terms["__all__"] or truncs["__all__"]:
            break
    assert given > 0 and given == pytest.approx(received) and given == pytest.approx(env.energy_given)


@pytest.mark.parametrize(
    "settings",
    [
        {"give_predator": 1},
        {"family_predator_count": 0},
        {"give_predator_rate": 0},
        {"give_predator_range": 0},
        {"give_predator_keep": -1},
        {"give_predator_rate": float("nan")},
    ],
)
def test_bad_settings_are_refused(settings):
    with pytest.raises(ValueError):
        PredPreyGrassContinuous(dict(WORLD, **settings))
