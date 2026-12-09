"""Two sexes: only females bear, a carrying mother is slower, and the
hard-coded rule by which males pass their surplus to mothers."""

import numpy as np
import pytest

from predpreygrass.non_evolutionary.continuous_space.aging_family_provisioning.analysis import fathers_screen, surplus_screen
from predpreygrass.non_evolutionary.continuous_space.aging_family_provisioning.config.config_env import DEPENDENTS_MAIN, SEXES
from predpreygrass.non_evolutionary.continuous_space.aging_family_provisioning.environment import PredPreyGrassContinuous
from predpreygrass.non_evolutionary.continuous_space.aging_family_provisioning.geometry import Vector

STOP = 47  # an action with speed 0


def world(predators=4, **extra):
    config = {
        "predator_count": predators,
        "prey_count": 1,
        "dependency_duration": 50,
        "predator_sexes": True,
        "aging_predator_maturity_age": 10,
        "aging_predator_fertility_end": 1000,
        "energy_predator_satiation": 0.75,
    }
    config.update(extra)
    env = PredPreyGrassContinuous(config)
    env.reset(seed=0)
    env.action_repeat = 1
    for i, predator in enumerate(env.predators):
        predator.position = Vector(100.0 + 100 * i, 100.0)
        predator.velocity = Vector(0.0, 0.0)
        predator.energy = 8.0
        predator.age = 100
    env.prey[0].position = Vector(600.0, 600.0)
    return env


def stop(env, steps=1):
    for _ in range(steps):
        out = env.step({agent: STOP for agent in env.active})
    return out


def test_off_by_default():
    env = PredPreyGrassContinuous()
    env.reset(seed=0)
    assert all(p.sex is None for p in env.predators)
    assert not env.sexes and env.carry_speed == 1.0 and env.father_provisioning is None


def test_founders_are_female_and_male_in_turn():
    env = world()
    assert [p.sex for p in env.predators] == ["female", "male", "female", "male"]
    assert all(prey.sex is None for prey in env.prey)


def test_only_females_conceive_and_the_nearest_fertile_male_is_the_father():
    env = world()
    f0, m1, f2, m3 = env.predators
    f2.energy = m1.energy = 13.0
    m3.position = Vector(310.0, 100.0)  # 10 from f2; m1 is 100 away
    stop(env)
    assert not m1.dependents and not f0.dependents
    assert len(f2.dependents) == 1
    child = f2.dependents[0]
    assert child[4] == m3.id and child[5] in ("female", "male")
    assert env.births["predator"] == 1


def test_a_post_fertile_or_immature_male_is_no_father():
    env = world()
    f0, m1, f2, m3 = env.predators
    m3.position = Vector(110.0, 100.0)
    m3.age = 2000  # post-fertile
    f0.energy = 13.0
    stop(env)
    assert f0.dependents[0][4] == m1.id
    env = world()
    f0, m1, f2, m3 = env.predators
    m1.age, m3.age = 0, 2000
    f0.energy = 13.0
    stop(env, 3)
    assert not f0.dependents and env.births["predator"] == 0
    assert f0.energy > 12.0  # she paid nothing


def test_no_conception_without_a_living_male():
    env = world(predators=1)
    (female,) = env.predators
    female.energy = 13.0
    stop(env, 3)
    assert not female.dependents and env.birth_log == []


def test_a_child_becomes_an_agent_of_its_sex():
    env = world()
    f0 = env.predators[0]
    f0.dependents = [[49, 0, 0, None, "predator_1", "male"]]
    stop(env)
    assert not f0.dependents and len(env.predators) == 5
    assert env.predators[-1].sex == "male" and env.predators[-1].age == 50


def test_a_carrying_predator_is_slower():
    env = world(dependency_carry_speed=0.7)
    f0, m1 = env.predators[:2]
    top = env.top_speed["predator"]
    f0.dependents = [[0, 0, 0, None, m1.id, "female"]]
    stop(env)
    assert f0.max_speed == pytest.approx(0.7 * top) and m1.max_speed == top
    f0.dependents = []
    stop(env)
    assert f0.max_speed == top


def test_the_handicap_holds_for_the_first_move_after_a_change():
    env = world(dependency_carry_speed=0.7)
    f0, m1 = env.predators[:2]
    top = env.top_speed["predator"]
    f0.energy = 13.0
    stop(env)  # conception
    assert len(f0.dependents) == 1 and f0.max_speed == pytest.approx(0.7 * top)
    f0.velocity = Vector(0.0, 0.0)
    before = f0.position.x
    env.step({agent: 0 for agent in env.active})  # full speed, one physics step
    assert abs(env.torus.distance(f0.position, Vector(before, 100.0))) <= 0.7 * top + 1e-9
    f0.dependents[0][0] = 49
    stop(env)  # the child comes of age in this step
    assert not f0.dependents and f0.max_speed == top
    # An orphan fostered at a death slows its new carer at once.
    env = world(dependency_carry_speed=0.7, dependency_fostering="any")
    f0, m1, f2, m3 = env.predators
    m3.age = 2000  # post-fertile: can foster
    f0.dependents = [[5, 0, 0, None, m1.id, "male"]]
    f0.energy = 1e-9  # starves in this step
    stop(env)
    assert len(m3.dependents) == 1 and m3.max_speed == pytest.approx(0.7 * top)


def test_the_handicap_multiplies_the_decline_with_age():
    env = world(
        dependency_carry_speed=0.5,
        aging_predator_speed_decline_start=100,
        aging_predator_speed_decline_end=200,
        aging_predator_speed_old_fraction=0.6,
    )
    f0 = env.predators[0]
    f0.age = 149
    f0.dependents = [[0, 0, 0, None, "predator_1", "female"]]
    stop(env)
    assert f0.max_speed == pytest.approx(env.top_speed["predator"] * 0.8 * 0.5)


def catch(env, predator, prey_energy=10.0):
    """One physics step's energy bookkeeping with one catch."""
    env.time_step += 1
    env._energy([(predator, prey_energy)], {}, {}, {}, {})


def test_a_father_passes_his_surplus_to_the_mother_of_his_youngest_child():
    env = world(predator_father_provisioning="father", predator_father_provisioning_keep=9.0, energy_catch_efficiency_predator=1.0)
    f0, m1, f2, m3 = env.predators
    f0.dependents = [[30, 0, 0, None, m1.id, "male"]]
    f2.dependents = [[5, 0, 20, None, m1.id, "female"], [2, 0, 30, None, m3.id, "male"]]
    assert env._provider(m1) == "father" and env._provider(f0) is None
    rest = env.resting_cost["predator"]
    catch(env, m1)  # 8 + 10: keeps 9, gives 9 to f2 (his youngest is hers)
    assert m1.energy == pytest.approx(9.0 - rest)
    assert f2.energy == pytest.approx(8.0 + 9.0 - rest) and f0.energy == pytest.approx(8.0 - rest)
    assert env.transfer_log == [(m1.id, f2.id, pytest.approx(9.0), pytest.approx(9.0), 0)]


def test_a_male_without_dependent_children_gives_nothing():
    env = world(predator_father_provisioning="father", predator_father_provisioning_keep=9.0, energy_catch_efficiency_predator=1.0)
    f0, m1, f2, m3 = env.predators
    f0.dependents = [[30, 0, 0, None, m1.id, "male"]]
    assert env._provider(m3) is None
    catch(env, m3)
    assert m3.energy == pytest.approx(18.0 - env.resting_cost["predator"]) and env.transfer_log == []


def test_out_of_range_the_gift_is_lost_and_what_she_cannot_hold_too():
    env = world(
        predator_father_provisioning="father",
        predator_father_provisioning_keep=9.0,
        predator_father_provisioning_range=50,
        energy_catch_efficiency_predator=1.0,
    )
    f0, m1, f2, m3 = env.predators
    f2.dependents = [[5, 0, 20, None, m1.id, "female"]]  # 100 away
    catch(env, m1)
    assert f2.energy == pytest.approx(8.0 - env.resting_cost["predator"])
    assert env.transfer_log == [(m1.id, None, pytest.approx(9.0), 0.0, 0)]
    f2.position = Vector(210.0, 100.0)
    f2.energy = 20.0
    m1.energy = 8.0
    catch(env, m1)  # she holds 4 more (the cap is 24)
    assert env.transfer_log[-1] == (m1.id, f2.id, pytest.approx(9.0), pytest.approx(4.0), 1)


def test_any_male_gives_to_the_nearest_carrying_predator():
    env = world(predator_father_provisioning="any_male", predator_father_provisioning_keep=9.0, energy_catch_efficiency_predator=1.0)
    f0, m1, f2, m3 = env.predators
    assert env._provider(m3) is None  # nobody carries a child
    f0.dependents = [[30, 0, 0, None, m1.id, "male"]]
    f2.dependents = [[5, 0, 20, None, m1.id, "female"]]
    assert env._provider(m3) == "father" and env._provider(f2) is None
    catch(env, m3)  # m3 at 400: f2 (300) is nearer than f0 (100)
    assert env.transfer_log == [(m3.id, f2.id, pytest.approx(9.0), pytest.approx(9.0), 0)]


def test_a_giving_male_catches_when_satiated_and_other_males_do_not():
    env = world(predator_father_provisioning="father", predator_father_provisioning_keep=9.0)
    f0, m1, f2, m3 = env.predators
    f0.dependents = [[30, 0, 0, None, m1.id, "male"]]
    m1.energy = m3.energy = 20.0  # above satiation (18)
    prey = env.prey[0]
    prey.position = Vector(m1.position.x, m1.position.y)
    assert env._contacts(prey)[0] is m1
    prey.position = Vector(m3.position.x, m3.position.y)
    assert env._contacts(prey)[0] is None


def test_settings_are_validated():
    for bad in (
        {"predator_sexes": True},
        {"dependency_carry_speed": 0.7},
        {"dependency_duration": 50, "dependency_carry_speed": 0.0},
        {"dependency_duration": 50, "dependency_carry_speed": 1.5},
        {"dependency_duration": 50, "predator_father_provisioning": "father"},
        {"dependency_duration": 50, "predator_sexes": True, "predator_father_provisioning": "father"},
        {"dependency_duration": 50, "predator_sexes": True, "energy_predator_satiation": 0.75, "predator_father_provisioning": "mother"},
        {"dependency_duration": 50, "predator_sexes": True, "predator_father_provisioning_range": 100},
        {"dependency_duration": 50, "predator_sexes": True, "predator_father_provisioning_keep": 12.0},
    ):
        with pytest.raises(ValueError):
            PredPreyGrassContinuous(bad)


def test_the_screen_world_and_the_same_episode_twice():
    assert SEXES == dict(DEPENDENTS_MAIN, predator_count=8, predator_sexes=True)

    def play():
        env = PredPreyGrassContinuous(dict(SEXES, dependency_carry_speed=0.7, **fathers_screen.ARMS["father"]))
        env.reset(seed=5)
        for step in range(300):
            if not env.active:
                break
            env.step({agent: (step * 7 + i) % 48 for i, agent in enumerate(env.active)})
        return [(p.id, p.sex, p.energy, p.age, len(p.dependents)) for p in env.predators], env.transfer_log

    assert play() == play()
    env = PredPreyGrassContinuous(dict(SEXES, dependency_carry_speed=0.7))
    env.reset(seed=5)
    assert [p.sex for p in env.predators].count("female") == 4


def test_the_gate_of_a_fifth():
    def rows(children):
        return [{"children": {"all": {"independent": n}}} for n in children]

    import numpy as np

    assert surplus_screen.a_fifth_more(rows([5, 5]), rows([6, 6]), np.random.default_rng(0))["at_least_20pct_up"]
    assert not surplus_screen.a_fifth_more(rows([5, 6]), rows([6, 7]), np.random.default_rng(0))["at_least_20pct_up"]
    assert not surplus_screen.a_fifth_more(rows([0, 0]), rows([1, 1]), np.random.default_rng(0))["met"]


def _episode(outcome, independent=1):
    fates = {"independent": independent, "hungry": 0, "orphaned": 0, "unresolved": 0}
    return {
        "outcome": outcome, "physics_steps": 10, "predator_steps": 10, "prey_steps": 10, "predator_births": 1,
        "energy_eaten": 1.0, "transfers": 0, "transfers_without_recipient": 0, "energy_offered": 0, "energy_received": 0, "post_fertile_steps": 1,
        "children": {"cohort": dict(fates), "all": dict(fates)}, "mature_without_children": [10, 1],
    }


def test_direct_verdict_needs_a_failing_reference_and_a_viable_giving_arm():
    from predpreygrass.non_evolutionary.continuous_space.aging_family_provisioning.analysis import fathers_screen

    def rows(lasting, of=20):
        return [_episode("coexist" if i < lasting else "predators_extinct") for i in range(of)]

    arms = lambda reference, give: {name: rows(reference if name == "reference" else give) for name in fathers_screen.ARMS}
    met = fathers_screen.direct_report(arms(8, 18))
    assert met["met"] and met["father"]["lasting"] == met["father"]["lasting"] | {"reference": 8, "give": 18}
    # A viable reference: the premise fails, whatever the giving arm does.
    assert not fathers_screen.direct_report(arms(16, 20))["met"]
    # A giving arm below three quarters, or no better than the reference.
    assert not fathers_screen.direct_report(arms(8, 14))["met"]
    assert not fathers_screen.direct_report(arms(14, 15))["verdict"]["D2_more_lasting_episodes"]
    # The bars at the registered size: 150 of 200 is viable, 149 is not.
    def at(reference, give):
        return fathers_screen.direct_report({n: rows(reference if n == "reference" else give, 200) for n in fathers_screen.ARMS})["verdict"]
    assert at(149, 150) == {"D0_reference_not_viable": True, "D1_giving_viable": True, "D2_more_lasting_episodes": False}
    assert not at(150, 200)["D0_reference_not_viable"] and not at(100, 149)["D1_giving_viable"]
    # Only the reported arms doing well does not meet the test.
    only_reported = {n: rows(18 if n in ("any_male", "father_local") else 8) for n in fathers_screen.ARMS}
    assert not fathers_screen.direct_report(only_reported)["met"]
    # Section 13 names its own tested arm.
    home = {n: rows(18 if n == "home" else 8) for n in fathers_screen.HOME_ARMS}
    assert fathers_screen.direct_report(home, "home")["met"] and fathers_screen.direct_report(home, "home")["tested"] == "home"
    assert not fathers_screen.direct_report(home, "father")["met"]
    # Paired by seed: the same counts in other episodes give a wider interval.
    reference = rows(10)
    nested, crossed = rows(14), rows(14)[::-1]
    width = lambda give: (lambda ci: ci[1] - ci[0])(fathers_screen.lasting(reference, give, np.random.default_rng(0))["difference_ci95"])
    assert width(crossed) > width(nested)


def _carry_world(**extra):
    env = world(
        predator_father_provisioning="father", predator_father_provisioning_keep=12.0,
        predator_father_provisioning_range=100, predator_father_provisioning_carry=True, prey_count=2, dependency_duration=2000, **extra,
    )
    env.prey[1].position = Vector(700.0, 400.0)  # out of reach: the episode goes on after a catch
    f0, m1, f2, m3 = env.predators
    f0.dependents.append([0, 0, 0, None, m1.id, "female"])
    f0.position, m1.position = Vector(100.0, 100.0), Vector(500.0, 100.0)
    f2.position, m3.position = Vector(100.0, 700.0), Vector(500.0, 700.0)
    return env, f0, m1


def test_carry_needs_the_father_rule_and_a_range():
    for extra in ({"predator_father_provisioning": "any_male", "predator_father_provisioning_range": 100},
                  {"predator_father_provisioning": "father"}):
        with pytest.raises(ValueError):
            world(predator_father_provisioning_carry=True, **extra)


def test_a_father_carries_his_surplus_home_and_hands_it_over_within_the_range():
    env, mother, father = _carry_world()
    father.energy = 11.0
    env.prey[0].position = Vector(500.0, 100.0)
    env.prey[0].energy = 8.0
    stop(env)
    gain = env.catch_efficiency * 8.0
    assert father.load == pytest.approx(gain - 1.0) and not env.transfer_log
    before = mother.energy
    start = env.torus.distance(father.position, mother.position)
    stop(env, 5)  # his action is "stop", but he heads for her
    assert env.torus.distance(father.position, mother.position) < start - 5 and father.load > 0
    for _ in range(400):
        if not father.load:
            break
        stop(env)
    (giver, recipient, offered, received, _), = env.transfer_log
    assert (giver, recipient) == (father.id, mother.id) and offered == pytest.approx(gain - 1.0)
    assert env.torus.distance(father.position, mother.position) <= 100 + 2 * father.max_speed
    assert received > 0 and mother.energy > before - 1.0


def test_a_load_is_lost_when_the_child_is_gone_and_capped_at_the_energy_maximum():
    env, mother, father = _carry_world()
    father.load = 100.0
    father.energy = 11.0
    env.prey[0].position = Vector(500.0, 100.0)
    env.prey[0].energy = 8.0
    stop(env)
    assert father.load == env.max_energy["predator"]
    mother.dependents.clear()
    stop(env)
    (giver, recipient, offered, received, _), = env.transfer_log
    assert recipient is None and received == 0 and father.load == 0


def test_without_carry_nothing_is_loaded():
    env = world(predator_father_provisioning="father", predator_father_provisioning_keep=12.0)
    assert all(p.load == 0 for p in env.predators) and not env.father_carry


def test_a_full_mother_takes_only_what_she_can_hold_and_more_catches_add_to_the_load():
    env, mother, father = _carry_world()
    father.position = Vector(150.0, 100.0)  # within the range
    father.load = 5.0
    mother.energy = env.max_energy["predator"] - 2.0
    stop(env)
    (_, recipient, offered, received, _), = env.transfer_log
    assert recipient == mother.id and offered == 5.0 and received == pytest.approx(2.0) and father.load == 0
    # Out of range again, loaded, and a prey in his way: the load grows.
    father.position, father.load, father.energy = Vector(500.0, 100.0), 3.0, 12.0
    env.prey[0].position, env.prey[0].energy = Vector(500.0, 100.0), 4.0
    stop(env)
    assert father.load == pytest.approx(3.0 + env.catch_efficiency * 4.0) and len(env.transfer_log) == 1
