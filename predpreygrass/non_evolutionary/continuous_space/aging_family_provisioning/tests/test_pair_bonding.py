"""Pair bonding, step 2 (RESULTS.md, section 15): two kinds of male, the
father a mother returns to, the records, and the screen's statistic."""

import numpy as np
import pytest

from predpreygrass.non_evolutionary.continuous_space.aging_family_provisioning.analysis import pair_bonding_screen as screen
from predpreygrass.non_evolutionary.continuous_space.aging_family_provisioning.config.config_env import SEXES
from predpreygrass.non_evolutionary.continuous_space.aging_family_provisioning.environment import PredPreyGrassContinuous
from predpreygrass.non_evolutionary.continuous_space.aging_family_provisioning.geometry import Vector

STOP = 47  # an action with speed 0
RULE = dict(
    predator_father_provisioning="father",
    predator_father_provisioning_keep=12.0,
    predator_father_provisioning_range=100,
    predator_father_provisioning_carry=True,
    predator_male_kinds=True,
)


def world(predators=4, choice="last_giver", **extra):
    """Predators 100 apart on a line, female and male in turn; every male
    a provider."""
    config = {
        "predator_count": predators,
        "prey_count": 1,
        "dependency_duration": 50,
        "predator_sexes": True,
        "aging_predator_maturity_age": 10,
        "aging_predator_fertility_end": 1000,
        "energy_predator_satiation": 0.75,
        "predator_father_choice": choice,
    }
    config.update(RULE)
    config.update(extra)
    env = PredPreyGrassContinuous(config)
    env.reset(seed=0)
    env.action_repeat = 1
    for i, predator in enumerate(env.predators):
        predator.position = Vector(100.0 + 100 * i, 100.0)
        predator.velocity = Vector(0.0, 0.0)
        predator.energy = 8.0
        predator.age = 100
        if predator.sex == "male":
            predator.kind = "provider"
    env.prey[0].position = Vector(100.0, 600.0)
    return env


def stop(env, steps=1):
    for _ in range(steps):
        env.step({agent: STOP for agent in env.active})


def child(father, age=5, born_at=0, sex="male", kind="keeper"):
    return [age, 0, born_at, None, father.id, sex, kind if sex == "male" else None]


def test_off_by_default():
    env = PredPreyGrassContinuous(dict(SEXES))
    env.reset(seed=0)
    assert not env.male_kinds and env.father_choice == "nearest"
    assert all(p.kind is None and p.last_giver is None for p in env.predators)
    female = env.predators[0]
    for predator in env.predators:
        predator.age = env.aging["predator"]["maturity_age"]
    female.energy = 13.0
    env.step({agent: STOP for agent in env.active})
    assert len(female.dependents[0]) == 6  # no kind in the record
    assert env.conception_log[0][3] is None


def test_settings_are_validated():
    with pytest.raises(ValueError, match="predator_male_kinds needs"):
        PredPreyGrassContinuous(dict(SEXES, predator_male_kinds=True))
    with pytest.raises(ValueError, match="predator_male_kinds needs"):
        PredPreyGrassContinuous(dict(SEXES, **dict(RULE, predator_father_provisioning="any_male", predator_father_provisioning_carry=False)))
    with pytest.raises(ValueError, match="predator_male_kinds must"):
        PredPreyGrassContinuous(dict(SEXES, **dict(RULE, predator_male_kinds=1)))
    with pytest.raises(ValueError, match="predator_father_choice must"):
        PredPreyGrassContinuous(dict(SEXES, predator_father_choice="choosy"))
    with pytest.raises(ValueError, match="predator_father_choice needs"):
        PredPreyGrassContinuous({"predator_father_choice": "last_giver"})


def test_two_of_four_founding_males_are_providers_the_same_in_both_arms():
    def founders(arm, seed):
        env = PredPreyGrassContinuous(dict(SEXES, **screen.EXTRA, **screen.ARMS[arm]))
        env.reset(seed=seed)
        return [p.kind for p in env.predators], [(p.position.x, p.position.y, p.age) for p in env.predators]

    draws = set()
    for seed in range(20):
        kinds, places = founders("nearest", seed)
        assert kinds[0::2] == [None] * 4  # females
        assert sorted(kinds[1::2]) == ["keeper", "keeper", "provider", "provider"]
        assert founders("returns", seed) == (kinds, places)
        draws.add(tuple(kinds[1::2]))
        # The draw leaves the other random streams alone.
        plain = PredPreyGrassContinuous(dict(SEXES, **dict(screen.EXTRA, predator_male_kinds=False)))
        plain.reset(seed=seed)
        assert [(p.position.x, p.position.y, p.age) for p in plain.predators] == places
    assert len(draws) > 1


def test_a_keeper_never_gives_and_a_provider_follows_the_rule():
    env = world()
    f0, m1, f2, m3 = env.predators
    m3.kind = "keeper"
    f0.dependents = [child(m1)]
    f2.dependents = [child(m3)]
    assert env._provider(m1) == "father" and env._provider(m3) is None
    m1.energy = m3.energy = 23.0  # satiated
    env.prey[0].position = Vector(400.0, 100.0)  # on the keeper
    stop(env)
    assert env.prey[0].alive and m3.load == 0.0  # a satiated keeper does not catch


def test_a_son_gets_a_kind_at_conception_and_carries_it_as_an_agent():
    env = world()
    f0, m1 = env.predators[:2]
    records = []
    for _ in range(40):
        f0.energy = 13.0
        f0.dependents = []
        stop(env)
        records += f0.dependents
    assert len(records) == 40
    sons = [record[6] for record in records if record[5] == "male"]
    assert set(sons) == {"provider", "keeper"}
    assert all(record[6] is None for record in records if record[5] == "female")
    f0.energy = 8.0
    f0.dependents = [child(m1, age=49, kind="keeper"), child(m1, age=49, born_at=1, kind="provider")]
    stop(env)
    assert [p.kind for p in env.predators[-2:]] == ["keeper", "provider"]
    f0.dependents = [child(m1, age=49, born_at=2, sex="female")]
    stop(env)
    assert env.predators[-1].sex == "female" and env.predators[-1].kind is None


@pytest.mark.parametrize("choice", ["nearest", "last_giver"])
def test_the_remembered_male_is_the_father_at_any_distance_only_under_the_returns_rule(choice):
    env = world(choice=choice)
    f0, m1, f2, m3 = env.predators
    m1.position = Vector(110.0, 100.0)  # the nearest; m3 is 300 away
    f0.last_giver = m3.id
    f0.energy = 13.0
    stop(env)
    father = m3 if choice == "last_giver" else m1
    assert f0.dependents[0][4] == father.id
    (row,) = env.conception_log
    assert row[:6] == (f0.id, 0, father.id, "provider", choice == "last_giver", m1.id)


@pytest.mark.parametrize("state", ["dead", "post_fertile", "immature"])
def test_a_remembered_male_that_cannot_be_a_father_gives_way_to_the_nearest(state):
    env = world(predators=6)
    f0, m1, f2, m3, f4, m5 = env.predators
    # Both hand over in one step: the later in the environment's order is remembered.
    f0.dependents = [child(m1), child(m3, born_at=1)]
    f0.position = Vector(300.0, 100.0)
    m1.position = Vector(250.0, 100.0)
    m3.position = Vector(350.0, 100.0)
    m5.position = Vector(310.0, 100.0)  # the nearest
    f2.position = Vector(300.0, 400.0)
    f4.position = Vector(500.0, 400.0)
    m1.load = m3.load = 1.0
    stop(env)
    assert [t[:2] for t in env.transfer_log] == [(m1.id, f0.id), (m3.id, f0.id)]
    assert f0.last_giver == m3.id and not f0.dependents[2:]
    if state == "dead":
        m3.energy = 1e-9  # starves in this step
    else:
        m3.age = 2000 if state == "post_fertile" else 0
    f0.energy = 13.0
    stop(env)
    # Not m1, an earlier giver, though he is alive and fertile.
    assert f0.dependents[-1][4] == m5.id and env.conception_log[-1][4] is False
    assert f0.last_giver == m3.id  # the memory is not used up
    if state == "immature":
        m3.age = 100  # fertile again: remembered still
        f0.energy = 13.0
        stop(env)
        assert f0.dependents[-1][4] == m3.id and env.conception_log[-1][4] is True


def test_food_she_cannot_hold_leaves_no_memory_and_one_conception_does_not_use_it_up():
    env = world()
    f0, m1, f2, m3 = env.predators
    f0.dependents = [child(m1)]
    m3.position = Vector(110.0, 100.0)  # the nearest
    m1.position = Vector(150.0, 100.0)  # within the range
    f0.energy = 24.0  # full
    m1.load = 3.0
    stop(env)
    assert env.transfer_log[0][:2] == (m1.id, f0.id) and env.transfer_log[0][3] == 0.0
    assert f0.last_giver is None
    assert f0.dependents[-1][4] == m3.id  # conceived with the nearest
    m1.load = 3.0
    stop(env)  # she paid for a child, so she can hold it now
    assert f0.last_giver == m1.id
    for _ in range(2):
        f0.energy = 13.0
        stop(env)
        assert f0.dependents[-1][4] == m1.id


def test_a_hand_over_counts_at_a_conception_later_in_the_same_step():
    env = world()
    f0, m1, f2, m3 = env.predators
    f0.dependents = [child(m1)]
    m3.position = Vector(110.0, 100.0)  # the nearest
    m1.position = Vector(150.0, 100.0)  # within the range
    m1.load = 6.0  # lifts her from 8 to the threshold of 12
    stop(env)
    assert f0.last_giver == m1.id and len(f0.dependents) == 2
    assert f0.dependents[-1][4] == m1.id
    assert env.conception_log[0][2:6] == (m1.id, "provider", True, m3.id)


def test_a_void_hand_over_leaves_no_memory():
    env = world(predator_father_provisioning_void=True)
    f0, m1 = env.predators[:2]
    f0.dependents = [child(m1)]
    m1.load = 3.0
    stop(env)
    assert len(env.transfer_log) == 1 and f0.last_giver is None


def test_a_male_counts_from_the_first_step_he_could_be_a_father():
    env = world()
    f0, m1, f2, m3 = env.predators
    m1.age = 0  # immature: counts from age 10
    m3.age = 2000  # post-fertile: never counts
    stop(env, 5)
    assert env.male_log == {}
    stop(env, 10)
    assert list(env.male_log) == [m1.id]
    kind, first, steps = env.male_log[m1.id]
    assert kind == "provider" and first + steps == env.time_step == 15
    assert first == 15 - (m1.age - 10) - 1  # the step in which he turned 10
    m1.energy = 1e-9  # starves: his record stays, without more steps
    stop(env, 2)
    assert env.male_log == {m1.id: [kind, first, steps]}


def _row(seed, males, conceptions):
    """males: (id, kind, founder); conceptions: (father, fate)."""
    return {
        "seed": seed,
        "outcome": "coexist",
        "energy_handed_over": 0.0,
        "energy_received": 0.0,
        "males": [[agent, kind, 0, 100, founder, None] for agent, kind, founder in males],
        "conceptions": [["f", 10 * i, father, None, False, father, "male", fate] for i, (father, fate) in enumerate(conceptions)],
    }


def test_children_count_for_their_fathers_kind_only_when_independent():
    row = _row(
        1,
        [("a", "provider", True), ("b", "keeper", True), ("c", "keeper", False), ("d", "provider", False)],
        [("a", "independent"), ("a", "hungry"), ("a", "independent"), ("b", "unresolved"), ("c", "independent"), ("c", "orphaned")],
    )
    assert screen.tally(row) == {"provider": [2, 2, 200], "keeper": [1, 2, 200]}
    assert screen.tally(row, founders=True) == {"provider": [2, 1, 100], "keeper": [0, 1, 100]}
    assert screen.tally(row, founders=False) == {"provider": [0, 1, 100], "keeper": [1, 1, 100]}
    assert screen.table([row, row]).tolist() == [[2, 2, 200, 1, 2, 200]] * 2
    told = screen.describe([row])
    assert told["provider"]["children"] == {"independent": 2, "hungry": 1, "orphaned": 0, "unresolved": 0}
    assert told["keeper"]["children"] == {"independent": 1, "hungry": 0, "orphaned": 1, "unresolved": 1}
    assert told["later_children"] == 5 and told["later_children_same_father_share"] == pytest.approx(3 / 5)
    assert told["provider"]["largest_share_from_one_father"] == 1.0 and told["provider"]["males"] == 2


def test_the_lead_is_a_ratio_of_sums_and_zero_counts_give_no_number():
    assert screen.lead([30, 10, 0, 20, 20, 0]) == pytest.approx(3.0)  # 3 per provider, 1 per keeper
    assert screen.lead([30, 10, 500, 20, 20, 2000], per=2) == pytest.approx(6.0)
    assert screen.lead([0, 10, 0, 20, 20, 0]) == 0.0
    for sums in ([30, 0, 0, 20, 20, 0], [30, 10, 0, 0, 20, 0], [30, 10, 0, 20, 0, 0]):
        assert np.isnan(screen.lead(sums))
    assert screen.gain(3.0, 2.0) == pytest.approx(1.5)
    assert np.isnan(screen.gain(3.0, 0.0)) and np.isnan(screen.gain(np.nan, 2.0)) and np.isnan(screen.gain(1.0, np.nan))
    assert screen.interval(np.array([1.0, np.nan, 2.0])) is None
    low, high = screen.interval(np.arange(1001.0))
    assert (low, high) == (25.0, 975.0)


def _tables(provider_returns, provider_nearest, keeper=2.0, episodes=300, noise=0):
    rng = np.random.default_rng(1)

    def one(provider):
        data = np.zeros((episodes, 6))
        data[:, 0] = provider + (rng.integers(-noise, noise + 1, episodes) if noise else 0)
        data[:, 3] = keeper
        data[:, [1, 4]] = 4
        data[:, [2, 5]] = 1000
        return data

    return {"nearest": one(provider_nearest), "returns": one(provider_returns)}


def test_the_verdicts():
    index = screen.draws(300, 2000)
    assert index.shape == (2000, 300) and (index == screen.draws(300, 2000)).all()
    passed = screen.verdict(_tables(6.0, 3.0, noise=1), index)
    assert passed["verdict"] == "passed" and passed["P0"] and passed["P1"] and passed["P2"]
    assert passed["R_returns"]["value"] == pytest.approx(3.0, abs=0.1) and passed["Q"]["value"] == pytest.approx(2.0, abs=0.1)
    # Providers lead in both arms alike: P1 without P2.
    same = screen.verdict(_tables(6.0, 6.0, noise=1), index)
    assert same["verdict"] == "not passed" and same["P1"] and not same["P2"] and "not established" in same["reading"]
    # A lead below 1.20, though above 1 and larger than under the nearest rule.
    small = screen.verdict(_tables(2.2, 2.0), index)
    assert small["verdict"] == "not passed" and not small["P1"] and "reading" not in small
    # Too few children of one kind in one arm.
    few = _tables(6.0, 3.0)
    few["nearest"][:, 3] = 0
    few["nearest"][:99, 3] = 1
    assert screen.verdict(few, index)["verdict"] == "not answered"
    # Enough children, but a resample without any keeper's child: no interval.
    rare = _tables(6.0, 3.0)
    rare["nearest"][:, 3] = 0
    rare["nearest"][0, 3] = 100
    out = screen.verdict(rare, index)
    assert out["P0"] and out["Q"]["interval"] is None and out["P2"] is None and out["verdict"] == "not answered"
    assert out["P1"] is True  # reported, but the verdict is "not answered"


def test_the_same_seeds_are_drawn_in_both_arms():
    # Arms that are equal episode by episode give Q = 1 in every resample.
    tables = _tables(5.0, 5.0, noise=2)
    tables["returns"] = tables["nearest"].copy()
    index = screen.draws(300, 500)
    out = screen.estimate(tables, index)
    assert out["Q"]["value"] == 1.0 and out["Q"]["interval"] == [1.0, 1.0]


def test_an_episodes_records_must_fit_together():
    row = _row(1, [("a", "provider", True), ("b", "keeper", True)], [("a", "independent"), ("b", "hungry")])
    for c, kind in zip(row["conceptions"], ("provider", "keeper")):
        c[3] = kind
    row |= {"predator_births": 2, "children": {"all": {"independent": 1, "hungry": 1, "orphaned": 0, "unresolved": 0}}}
    screen.check(row)
    for change in (
        lambda r: r["conceptions"].append(list(r["conceptions"][0])),  # twice
        lambda r: r["males"].pop(),  # a father that is no counted male
        lambda r: r["conceptions"][0].__setitem__(3, "keeper"),  # the wrong kind
        lambda r: r["conceptions"][0].__setitem__(7, "unresolved"),  # another fate than the episode's
        lambda r: r.__setitem__("predator_births", 3),
    ):
        import copy

        bad = copy.deepcopy(row)
        change(bad)
        with pytest.raises(ValueError):
            screen.check(bad)
