"""Dependent children: a predator's child stays with its parent, at a cost,
until it becomes an agent."""

import pytest

from predpreygrass.non_evolutionary.continuous_space.aging_family_provisioning.analysis import dependency_screen as screen
from predpreygrass.non_evolutionary.continuous_space.aging_family_provisioning.environment import PredPreyGrassContinuous
from predpreygrass.non_evolutionary.continuous_space.aging_family_provisioning.geometry import Vector

STOP = 47  # an action with speed 0


def world(predators=1, **dependency):
    config = {"predator_count": predators, "prey_count": 1, "dependency_duration": 50}
    config.update({f"dependency_{key}": value for key, value in dependency.items()})
    env = PredPreyGrassContinuous(config)
    env.reset(seed=0)
    env.action_repeat = 1
    for i, predator in enumerate(env.predators):
        predator.position = Vector(100.0 + 100 * i, 100.0)
        predator.velocity = Vector(0.0, 0.0)
    env.prey[0].position = Vector(600.0, 600.0)
    return env, env.predators[0]


def stop(env, steps=1):
    for _ in range(steps):
        out = env.step({agent: STOP for agent in env.active})
    return out


def test_off_by_default():
    env = PredPreyGrassContinuous()
    env.reset(seed=0)
    env.action_repeat = 1
    env.predators[0].energy = 13.0
    stop(env)
    assert len(env.predators) == 7 and not env.predators[0].dependents
    assert env.dependent_log == [] and env.kin_log == [] and env.carry_exposure == {}


def test_a_birth_adds_a_child_to_its_parent_not_an_agent():
    env, parent = world()
    parent.energy = 13.0
    _, rewards, _, _, infos = stop(env)
    rest = env.resting_cost["predator"]
    assert len(env.predators) == 1 and len(parent.dependents) == 1
    assert parent.energy == pytest.approx(13.0 - rest - 5.0)
    assert rewards[parent.id] == 10.0 and infos[parent.id]["births"] == 1
    assert env.birth_log == [(parent.id, "predator", 1, 0)]


def test_each_child_costs_its_parent_energy():
    env, parent = world(cost=0.1)
    parent.dependents = [[0, 0, 0, None], [0, 0, 0, None]]
    parent.energy = 8.0
    stop(env)
    assert parent.energy == pytest.approx(8.0 - env.resting_cost["predator"] - 0.2)
    assert [child[0] for child in parent.dependents] == [1, 1]


def test_below_the_floor_the_youngest_goes_unfed_and_dies_at_the_limit():
    env, parent = world(cost=0.1, floor=4.0, hunger_limit=3)
    parent.dependents = [[10, 0, 0, None], [5, 0, 7, None]]
    parent.energy = 3.0
    stop(env)
    rest = env.resting_cost["predator"]
    assert parent.energy == pytest.approx(3.0 - rest - 0.1)  # only the older one is fed
    assert [child[1] for child in parent.dependents] == [0, 1]
    stop(env, 2)
    assert len(parent.dependents) == 1 and parent.dependents[0][2] == 0
    assert env.dependent_log == [(parent.id, 7, 2, "hungry", None)]
    # Now the remaining child is the youngest.
    stop(env)
    assert parent.dependents[0][1] == 1


def test_hunger_adds_up_over_separate_spells():
    env, parent = world(cost=0.1, floor=4.0, hunger_limit=2)
    parent.dependents = [[0, 0, 0, None]]
    parent.energy = 3.0
    stop(env)
    parent.energy = 9.0
    stop(env)
    assert parent.dependents[0][1] == 1
    parent.energy = 3.0
    stop(env)
    assert not parent.dependents and env.dependent_log[0][3] == "hungry"


def test_a_child_becomes_an_agent_at_the_end_of_its_dependency():
    env, parent = world()
    parent.dependents = [[48, 0, 3, None]]
    obs, _, terms, _, infos = stop(env)
    assert len(env.predators) == 1 and parent.dependents[0][0] == 49
    obs, _, terms, _, infos = stop(env)
    assert len(env.predators) == 2 and not parent.dependents
    child = env.predators[1]
    assert child.age == 50 and child.energy == 5.0 and child.ancestors == {parent.id}
    assert child.id in env.active and child.id in obs and terms[child.id] is False
    assert infos[child.id]["born"] and infos[child.id]["parent"] == parent.id
    assert env.dependent_log == [(parent.id, 3, 1, "independent", child.id)]
    assert env.torus.distance(child.position, parent.position) == pytest.approx(2 * parent.radius)


def test_children_die_with_their_parent():
    env, parent = world(predators=2, hunger_limit=5)
    parent.dependents = [[0, 0, 0, None], [0, 0, 4, None]]
    parent.energy = 0.001
    stop(env)
    assert parent not in env.predators
    assert env.dependent_log == [(parent.id, 0, 0, "orphaned", None), (parent.id, 4, 0, "orphaned", None)]


def test_spacing_and_the_most_children_at_once():
    env, parent = world(spacing=3, max=2)
    parent.energy = 24.0
    stop(env)  # physics step 0: a birth
    assert len(parent.dependents) == 1
    stop(env, 2)  # steps 1 and 2: too soon
    assert len(parent.dependents) == 1
    stop(env)  # step 3
    assert len(parent.dependents) == 2
    parent.energy = 24.0
    stop(env, 5)
    assert len(parent.dependents) == 2  # full


def test_children_count_towards_the_population_limit():
    config = {"predator_count": 2, "prey_count": 1, "dependency_duration": 50, "reproduction_max_predators": 3}
    env = PredPreyGrassContinuous(config)
    env.reset(seed=0)
    env.action_repeat = 1
    for predator in env.predators:
        predator.energy = 13.0
    stop(env)
    assert sum(len(p.dependents) for p in env.predators) == 1


def test_the_subsidy_goes_only_to_parents_with_children():
    env, parent = world(predators=2, subsidy=0.5)
    other = env.predators[1]
    parent.dependents = [[0, 0, 0, None]]
    parent.energy = other.energy = 6.0
    stop(env)
    rest = env.resting_cost["predator"]
    assert parent.energy == pytest.approx(6.5 - rest) and other.energy == pytest.approx(6.0 - rest)
    assert env.subsidy_paid == pytest.approx(0.5)


def test_time_with_and_without_children_and_satiated_is_counted():
    config = {"predator_count": 2, "prey_count": 1, "dependency_duration": 50, "energy_predator_satiation": 0.75}
    env = PredPreyGrassContinuous(config)
    env.reset(seed=0)
    env.action_repeat = 1
    first, second = env.predators
    first.dependents = [[0, 0, 0, None]]
    first.energy, second.energy = 6.0, 20.0
    stop(env)
    assert env.carry_exposure["fertile|with"] == [1, 0]
    assert env.carry_exposure["fertile|without"] == [1, 1]


def test_kin_distances_are_recorded():
    env, parent = world(predators=3)
    mother, stranger = env.predators[1], env.predators[2]
    parent.ancestors = frozenset({mother.id})
    parent.dependents = [[0, 0, 0, None]]
    env.time_step = 99
    stop(env)
    assert env.kin_log == [(100, parent.id, pytest.approx(100.0), pytest.approx(100.0), pytest.approx(100.0))]
    env.kin_log.clear()
    mother.dependents = [[0, 0, 0, None]]  # no longer free, still its parent
    env.time_step = 199
    stop(env)
    by_id = {record[1]: record for record in env.kin_log}
    assert by_id[parent.id][2:] == (pytest.approx(100.0), None, pytest.approx(200.0))
    assert by_id[mother.id][2:] == (None, None, pytest.approx(100.0))


def test_a_provider_keeps_only_up_to_the_keep_level():
    config = {
        "predator_count": 2,
        "prey_count": 1,
        "aging_predator_maturity_age": 10,
        "aging_predator_fertility_end": 100,
        "energy_predator_satiation": 0.75,
        "aging_predator_provisioning": "descendant",
        "aging_predator_provisioning_keep": 12.0,
    }
    env = PredPreyGrassContinuous(config)
    env.reset(seed=0)
    env.action_repeat = 1
    giver, child = env.predators
    prey = env.prey[0]
    giver.position, prey.position, child.position = Vector(100.0, 100.0), Vector(110.0, 100.0), Vector(500.0, 500.0)
    for animal in env.predators + env.prey:
        animal.velocity = Vector(0.0, 0.0)
    giver.age, giver.energy = 2000, 11.0
    child.ancestors, child.energy = frozenset({giver.id}), 6.0
    prey.energy = 8.0  # a catch is worth 4.0: 1.0 to keep, 3.0 to pass on
    stop(env)
    rest = env.resting_cost["predator"]
    assert giver.energy == pytest.approx(12.0 - rest) and child.energy == pytest.approx(9.0 - rest)
    assert env.transfer_log == [(giver.id, child.id, pytest.approx(3.0), pytest.approx(3.0), 0)]


@pytest.mark.parametrize("setting", [{"aging_predator_provisioning_keep": 12.0}, {"aging_predator_provisioning": "any", "energy_predator_satiation": 0.75, "aging_predator_provisioning_keep": 30.0}])
def test_invalid_keep_levels_are_rejected(setting):
    with pytest.raises(ValueError):
        PredPreyGrassContinuous(setting)


def foster_world(mode="ancestor", reach=None, **extra):
    config = {
        "predator_count": 3,
        "prey_count": 1,
        "dependency_duration": 50,
        "dependency_cost": 0.1,
        "dependency_floor": 4.0,
        "dependency_hunger_limit": 3,
        "dependency_max": 2,
        "dependency_fostering": mode,
        "dependency_fostering_range": reach,
        "aging_predator_maturity_age": 10,
        "aging_predator_fertility_end": 1000,
    }
    config.update(extra)
    env = PredPreyGrassContinuous(config)
    env.reset(seed=0)
    env.action_repeat = 1
    parent, granny, stranger = env.predators
    parent.position, granny.position, stranger.position = Vector(100.0, 100.0), Vector(300.0, 100.0), Vector(150.0, 100.0)
    env.prey[0].position = Vector(600.0, 600.0)
    for animal in env.predators:
        animal.velocity = Vector(0.0, 0.0)
        animal.energy = 8.0
    parent.age, granny.age, stranger.age = 100, 2000, 2000
    parent.ancestors = frozenset({granny.id})
    return env, parent, granny, stranger


def test_a_child_that_would_go_unfed_moves_to_its_grandparent():
    env, parent, granny, stranger = foster_world()
    parent.dependents = [[20, 0, 0, None], [5, 0, 7, None]]
    granny.dependents = [[30, 0, 1, None], [2, 0, 9, None]][:1]
    parent.energy = 3.0
    stop(env)
    rest = env.resting_cost["predator"]
    assert [c[2] for c in parent.dependents] == [0] and parent.energy == pytest.approx(3.0 - rest - 0.1)
    # In age order with the carer's own; never to the nearer stranger.
    assert [c[2] for c in granny.dependents] == [1, 7] and not stranger.dependents
    assert granny.dependents[1][1] == 0 and granny.dependents[1][3] == {granny.id, parent.id}
    assert env.foster_log == [(7, parent.id, granny.id, "short", 0)] and env.dependent_log == []
    # The carer is full now (2): the next one goes unfed.
    stop(env)
    assert parent.dependents[0][1] == 1


def test_a_carer_does_not_pay_in_the_step_a_child_arrives_whatever_the_order():
    energies = []
    for reverse in (False, True):
        env, parent, granny, _ = foster_world()
        if reverse:
            env.predators.reverse()
        parent.dependents = [[5, 0, 7, None]]
        parent.energy = 3.0
        stop(env)
        assert [c[2] for c in granny.dependents] == [7]
        energies.append(granny.energy)
    assert energies[0] == energies[1] == pytest.approx(8.0 - env.resting_cost["predator"])


def test_two_children_arriving_in_one_step_respect_the_carers_room():
    env, parent, granny, stranger = foster_world(dependency_max=1)
    stranger.ancestors = frozenset({granny.id})
    stranger.age = 100
    parent.dependents = [[5, 0, 7, None]]
    stranger.dependents = [[6, 0, 8, None]]
    parent.energy = stranger.energy = 3.0
    stop(env)
    assert len(granny.dependents) == 1 and len(parent.dependents) + len(stranger.dependents) == 1


def test_orphans_move_to_the_grandparent_and_keep_their_ancestors():
    env, parent, granny, _ = foster_world()
    parent.dependents = [[49, 0, 0, None], [5, 0, 7, None], [1, 0, 9, None]]
    parent.energy = 0.001
    stop(env)
    assert parent not in env.predators
    # The dying parent was short: its youngest left first; then, at its
    # death, the oldest. The carer is full (2), so the middle one is orphaned.
    assert [(f[0], f[3]) for f in env.foster_log] == [(9, "short"), (0, "orphan")]
    assert [(d[1], d[3]) for d in env.dependent_log if d[3] != "independent"] == [(7, "orphaned")]
    # The oldest has come of age with its carer: an agent with its own ancestors.
    child = env.predators[-1]
    assert child.age == 50 and child.ancestors == {granny.id, parent.id}
    assert (granny.id, 0, 0, "independent", child.id) in env.dependent_log


@pytest.mark.parametrize(
    "mode, reach, change, carer",
    [
        ("ancestor", 150, {}, None),  # the grandparent is 200 away
        ("ancestor", 250, {}, "granny"),
        ("any", None, {}, "stranger"),  # the nearest post-fertile predator
        ("ancestor", None, {"energy": 3.5}, None),  # the carer is short itself
        ("ancestor", None, {"age": 500}, None),  # still fertile
    ],
)
def test_who_can_foster(mode, reach, change, carer):
    env, parent, granny, stranger = foster_world(mode, reach)
    for key, value in change.items():
        setattr(granny, key, value)
    parent.dependents = [[5, 0, 7, None]]
    parent.energy = 3.0
    stop(env)
    carers = {"granny": granny, "stranger": stranger}
    for name, animal in carers.items():
        assert bool(animal.dependents) is (name == carer)
    assert bool(parent.dependents) is (carer is None)


def test_founding_families():
    config = {"predator_count": 6, "founders_predator_families": 2, "founders_predator_family_children": 2}
    env = PredPreyGrassContinuous(config)
    env.reset(seed=4)
    plain = PredPreyGrassContinuous({"predator_count": 6})
    plain.reset(seed=4)
    for start in (0, 3):
        parent, children = env.predators[start], env.predators[start + 1 : start + 3]
        assert 5000 <= parent.age <= 6000 and not parent.ancestors
        # The parent stands where it would have stood; its children beside it.
        assert (parent.position.x, parent.position.y) == (plain.predators[start].position.x, plain.predators[start].position.y)
        for child in children:
            assert 1500 <= child.age <= 3000 and child.ancestors == {parent.id}
            assert env.torus.distance(child.position, parent.position) == pytest.approx(2 * parent.radius)
    # Prey and grass start as without families.
    assert [(a.position.x, a.position.y) for a in env.prey] == [(a.position.x, a.position.y) for a in plain.prey]
    again = PredPreyGrassContinuous(config)
    again.reset(seed=4)
    assert [a.age for a in again.predators] == [a.age for a in env.predators]


def test_founders_can_start_as_adults():
    env = PredPreyGrassContinuous({"aging_predator_initial_age_max": 400, "aging_predator_initial_age_min": 300})
    env.reset(seed=1)
    assert all(300 <= p.age <= 400 for p in env.predators) and all(p.age == 0 for p in env.prey)


@pytest.mark.parametrize(
    "setting",
    [
        {"dependency_cost": 0.1},  # needs a duration
        {"dependency_duration": 0},
        {"dependency_duration": 10, "dependency_cost": -1},
        {"dependency_duration": 10, "dependency_hunger_limit": 0},
        {"dependency_duration": 10, "dependency_max": 0},
        {"dependency_duration": 10, "dependency_spacing": -1},
        {"aging_predator_initial_age_min": 5},  # above the maximum (0)
        {"dependency_fostering": "ancestor"},  # needs a duration
        {"founders_predator_families": 4},  # 12 founders needed, 6 given
        {"founders_predator_families": 2, "founders_predator_parent_age": [6000, 5000]},
        {"dependency_duration": 10, "dependency_fostering": "kin"},
        {"dependency_duration": 10, "dependency_fostering_range": 100},  # needs fostering
    ],
)
def test_invalid_dependency_settings_are_rejected(setting):
    with pytest.raises(ValueError):
        PredPreyGrassContinuous(setting)


def cell(coexist=40, independent=200, hungry=100, orphaned=30, satiated=20):
    return {
        "episodes": 50,
        "coexist": coexist,
        "cohort_resolved": independent + hungry + orphaned,
        "cohort_died": hungry + orphaned,
        "cohort_died_share": (hungry + orphaned) / (independent + hungry + orphaned),
        "mature_without_children_steps": 100,
        "mature_without_children_satiated": satiated,
    }


def test_the_pilot_conditions_and_choice():
    assert screen.cell_passes(cell())
    assert not screen.cell_passes(cell(coexist=37))  # under three quarters
    assert screen.cell_passes(cell(coexist=38))
    assert not screen.cell_passes(cell(independent=200, hungry=10, orphaned=10))  # under 20% died
    assert screen.cell_passes(cell(independent=200, hungry=50, orphaned=0))  # exactly 20%
    assert not screen.cell_passes(cell(independent=40, hungry=200, orphaned=0))  # over 80%
    assert not screen.cell_passes(cell(independent=100, hungry=100, orphaned=0))  # under 5 per episode
    cells = {"a": cell(hungry=300), "b": cell(hungry=110), "c": cell(coexist=10, hungry=103)}
    assert screen.choose(cells) == "b"
    assert screen.choose({"c": cells["c"]}) is None
    assert screen.spare(cell(satiated=10)) and not screen.spare(cell(satiated=9))
    assert screen.cell_passes(cell(independent=100, hungry=400, orphaned=0))  # exactly 80%
    assert not screen.cell_passes(cell(independent=99, hungry=400, orphaned=0))


def test_an_exact_tie_goes_to_the_first_cell():
    # 30% and 50% died: equally far from 40% (floats would prefer the second).
    cells = {"a": cell(independent=700, hungry=300, orphaned=0), "b": cell(independent=500, hungry=500, orphaned=0)}
    assert screen.choose(cells) == "a"
    assert screen.choose(dict(reversed(cells.items()))) == "b"


def test_h3_needs_ten_percent_more_whole_children_and_an_interval_above_zero():
    import numpy as np

    def rows(values):
        return [{"children": {"all": {"independent": value}}} for value in values]

    rng = np.random.default_rng(0)
    assert screen.more_children(rows([10] * 20), rows([11] * 20), rng)["met"]
    assert not screen.more_children(rows([10] * 20), rows([11] * 19 + [10]), rng)["at_least_10pct_up"]
    # 10% more in total, but through one episode only: the interval reaches 0.
    result = screen.more_children(rows([10] * 20), rows([10] * 19 + [30]), rng)
    assert result["at_least_10pct_up"] and not result["met"]


def test_the_cohort_is_children_born_before_the_last_dependency_period():
    from predpreygrass.non_evolutionary.continuous_space.aging_family_provisioning import measure_lifespans

    assert measure_lifespans.fates_by_group([(6499, "hungry"), (6500, "hungry"), (10, "unresolved")], 6500) == {
        "cohort": {"independent": 0, "hungry": 1, "orphaned": 0, "unresolved": 1},
        "all": {"independent": 0, "hungry": 2, "orphaned": 0, "unresolved": 1},
    }
