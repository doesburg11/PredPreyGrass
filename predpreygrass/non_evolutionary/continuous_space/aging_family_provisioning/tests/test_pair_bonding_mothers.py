"""Pair bonding, step 3a (RESULTS.md, section 17): two kinds of female, the
nearness requirement of the return rule, the records, and the statistic."""

import copy
import json

import numpy as np
import pytest

from predpreygrass.non_evolutionary.continuous_space.aging_family_provisioning.analysis import pair_bonding_mothers as mothers
from predpreygrass.non_evolutionary.continuous_space.aging_family_provisioning.analysis import pair_bonding_screen as screen
from predpreygrass.non_evolutionary.continuous_space.aging_family_provisioning.config.config_env import SEXES
from predpreygrass.non_evolutionary.continuous_space.aging_family_provisioning.environment import PredPreyGrassContinuous
from predpreygrass.non_evolutionary.continuous_space.aging_family_provisioning.geometry import Vector
from predpreygrass.non_evolutionary.continuous_space.aging_family_provisioning.tests.test_pair_bonding import RULE, child, stop
from predpreygrass.non_evolutionary.continuous_space.aging_family_provisioning.tests.test_pair_bonding import world as base_world


def world(predators=4, **extra):
    """test_pair_bonding's world with the near-return rule; every female a returner."""
    env = base_world(predators, predator_father_choice_range=100, predator_female_kinds=True, **extra)
    for predator in env.predators:
        if predator.sex == "female":
            predator.kind = "returner"
    return env


def test_off_by_default_and_validated():
    env = PredPreyGrassContinuous(dict(SEXES))
    assert not env.female_kinds and env.father_choice_range is None
    with pytest.raises(ValueError, match="predator_female_kinds needs"):
        PredPreyGrassContinuous(dict(SEXES, predator_female_kinds=True))
    with pytest.raises(ValueError, match="predator_female_kinds must"):
        PredPreyGrassContinuous(dict(SEXES, predator_father_choice="last_giver", predator_female_kinds=1))
    for bad in (0, -5, "near"):
        with pytest.raises(ValueError, match="predator_father_choice_range"):
            PredPreyGrassContinuous(dict(SEXES, predator_father_choice="last_giver", predator_father_choice_range=bad))
    with pytest.raises(ValueError, match="predator_father_choice_range"):
        PredPreyGrassContinuous(dict(SEXES, predator_father_choice_range=100))


def test_two_of_four_founding_females_are_returners_and_the_males_are_drawn_as_in_step_2():
    draws = set()
    for seed in range(20):
        env = PredPreyGrassContinuous(dict(SEXES, **mothers.EXTRA))
        env.reset(seed=seed)
        kinds = [p.kind for p in env.predators]
        assert sorted(kinds[0::2]) == ["non_returner", "non_returner", "returner", "returner"]
        draws.add(tuple(kinds[0::2]))
        before = PredPreyGrassContinuous(dict(SEXES, **screen.EXTRA, **screen.ARMS["returns"]))
        before.reset(seed=seed)
        assert [p.kind for p in before.predators][1::2] == kinds[1::2]
        assert [(p.position.x, p.position.y, p.age) for p in before.predators] == [(p.position.x, p.position.y, p.age) for p in env.predators]
    assert len(draws) > 1


def test_a_child_gets_the_kind_of_its_sex_at_conception_and_carries_it():
    env = world()
    f0, m1 = env.predators[:2]
    records = []
    for _ in range(40):
        f0.energy = 13.0
        f0.dependents = []
        stop(env)
        records += f0.dependents
    assert {r[6] for r in records if r[5] == "male"} == {"provider", "keeper"}
    assert {r[6] for r in records if r[5] == "female"} == {"returner", "non_returner"}
    f0.energy = 8.0
    f0.dependents = [child(m1, age=49, sex="female")]
    f0.dependents[0][6] = "non_returner"
    stop(env)
    assert env.predators[-1].sex == "female" and env.predators[-1].kind == "non_returner"


@pytest.mark.parametrize("distance, kind, father", [(99.9, "returner", "m3"), (100.1, "returner", "m1"), (50.0, "non_returner", "m1")])
def test_the_remembered_male_is_the_father_only_of_a_returner_and_only_within_the_range(distance, kind, father):
    env = world()
    f0, m1, f2, m3 = env.predators
    f0.kind = kind
    f0.position = Vector(300.0, 300.0)
    m1.position = Vector(300.0, 340.0)  # the nearest
    m3.position = Vector(300.0 + distance, 300.0)
    f2.position = Vector(600.0, 300.0)
    f0.last_giver = m3.id
    f0.energy = 13.0
    stop(env)
    expected = m3 if father == "m3" else m1
    assert f0.dependents[0][4] == expected.id
    (row,) = env.conception_log
    assert row[2] == expected.id and row[4] is (father == "m3") and row[5] == m1.id
    assert row[7] == kind and row[8] is True and row[9] == pytest.approx(distance, abs=1e-6)


def test_a_dead_or_infertile_remembered_male_is_recorded_as_such():
    env = world()
    f0, m1, f2, m3 = env.predators
    f0.last_giver = m3.id
    m3.age = 2000  # post-fertile
    f0.energy = 13.0
    stop(env)
    assert env.conception_log[-1][2] == m1.id and env.conception_log[-1][8] is False and env.conception_log[-1][9] is not None
    m3.energy = 1e-9  # starves
    f0.energy = 13.0
    stop(env)
    assert env.conception_log[-1][8:10] == (False, None)
    env = world()
    env.predators[0].energy = 13.0
    stop(env)
    assert env.conception_log[-1][8:10] == (False, None)  # she remembers nobody


def test_a_female_counts_from_the_first_step_she_could_conceive():
    env = world()
    f0, m1, f2, m3 = env.predators
    f0.age = 0  # immature: counts from age 10
    f2.age = 2000  # post-fertile: never counts
    stop(env, 15)
    assert list(env.female_log) == [f0.id]
    kind, first, steps = env.female_log[f0.id]
    assert kind == "returner" and first + steps == env.time_step == 15 and first == 15 - (f0.age - 10) - 1
    assert set(env.male_log) == {m1.id, m3.id}


def test_step_2s_arms_play_as_before_the_new_settings():
    """The new records and settings leave step 2's episodes unchanged: the
    conceptions keep their first seven fields and the fate after them."""
    env = PredPreyGrassContinuous(dict(SEXES, **screen.EXTRA, **screen.ARMS["returns"]))
    env.reset(seed=3)
    for predator in env.predators:
        predator.age = 2000
    env.predators[0].energy = 13.0
    env.step({agent: 47 for agent in env.active})
    row = env.conception_log[0]
    assert len(row) == 16 and row[7] is None and env.predators[0].kind is None


def _row(seed=1):
    """Two mothers of each kind; conception: mother, step, father, father's kind, fate."""
    males = [["m1", "provider", 0, 100, True, None], ["m2", "keeper", 0, 50, False, None]]
    females = [["a", "returner", 0, 100, True], ["b", "returner", 5, 40, False], ["c", "non_returner", 0, 100, True], ["d", "non_returner", 0, 100, False]]
    kinds = {f[0]: f[1] for f in females}
    events = [
        ("a", 10, "m1", "independent"), ("a", 20, "m1", "independent"), ("a", 30, "m2", "hungry"),
        ("b", 15, "m2", "independent"), ("b", 40, "m1", "unresolved"),
        ("c", 12, "m1", "independent"), ("c", 22, "m2", "orphaned"),
        ("d", 50, "m2", "hungry"),
    ]  # fmt: skip
    conceptions = [[m, t, f, "provider" if f == "m1" else "keeper", False, f, "male", fate, kinds[m], False, None] for m, t, f, fate in events]
    fates = {fate: sum(e[3] == fate for e in events) for fate in ("independent", "hungry", "orphaned", "unresolved")}
    return {
        "seed": seed, "outcome": "coexist", "energy_handed_over": 0.0, "energy_received": 0.0, "predator_births": len(events),
        "children": {"all": fates}, "males": males, "females": females, "conceptions": conceptions,
    }  # fmt: skip


def test_the_counts_of_an_episode():
    row = _row()
    mothers.check(row)
    got = dict(zip(mothers.COLUMNS, mothers.tally(row)))
    assert [got[f"{x}_returner"] for x in "CMELP"] == [3, 2, 140, 3, 2]  # later: a twice (m1, m2), b once (m1)
    assert [got[f"{x}_non_returner"] for x in "CMELP"] == [1, 2, 200, 1, 0]
    assert [got[f"{x}_provider"] for x in "CME"] == [3, 1, 100] and [got[f"{x}_keeper"] for x in "CME"] == [1, 1, 50]
    founders = dict(zip(mothers.COLUMNS, mothers.tally(row, True)))
    assert [founders[f"{x}_returner"] for x in "CMELP"] == [2, 1, 100, 2, 1] and founders["M_keeper"] == 0
    sums = mothers.table([row, row]).sum(axis=0)
    assert mothers.mothers_lead(sums) == pytest.approx((3 / 2) / (1 / 2))
    assert mothers.mothers_lead(sums, "E") == pytest.approx((3 / 140) / (1 / 200))
    assert mothers.provider_lead(sums) == pytest.approx(3.0)
    assert mothers.mechanism(sums) == pytest.approx(2 / 3 - 0.0)
    told = mothers.describe([row])
    assert told["all"]["returner"]["conceptions_per_female"] == 2.5 and told["all"]["returner"]["unresolved"] == 1
    assert told["later_born"]["non_returner"]["independent_per_conception"] == 0.0
    for change in (
        lambda r: r["females"].pop(),  # a mother that is no counted female
        lambda r: r["conceptions"][0].__setitem__(8, "non_returner"),  # the wrong kind
        lambda r: r["females"].append(list(r["females"][0])),  # twice
    ):
        bad = copy.deepcopy(row)
        change(bad)
        with pytest.raises(ValueError):
            mothers.check(bad)


def test_measures_that_cannot_be_computed():
    names = mothers.COLUMNS
    base = dict.fromkeys(names, 10.0)
    for name, measure in (("M_returner", mothers.mothers_lead), ("C_non_returner", mothers.mothers_lead), ("L_returner", mothers.mechanism), ("L_non_returner", mothers.mechanism), ("C_keeper", mothers.provider_lead)):  # fmt: skip
        sums = [0.0 if n == name else base[n] for n in names]
        assert np.isnan(measure(sums))
    zero = [0.0 if n == "C_returner" else base[n] for n in names]
    assert mothers.mothers_lead(zero) == 0.0


def _data(f=1.0, r=2.0, d=0.0, episodes=600, noise=True, later=4):
    rng = np.random.default_rng(2)
    data = np.zeros((episodes, len(mothers.COLUMNS)))

    def put(name, value):
        data[:, mothers.COLUMNS.index(name)] = value

    wobble = rng.integers(-1, 2, episodes) if noise else 0
    put("C_returner", 20 * f + wobble), put("C_non_returner", 20 + (rng.integers(-1, 2, episodes) if noise else 0))
    put("C_provider", 20 * r), put("C_keeper", 20)
    for kind in mothers.FEMALES + screen.KINDS:
        put(f"M_{kind}", 4), put(f"E_{kind}", 1000)
    put("L_returner", later), put("L_non_returner", later)
    put("P_returner", later * (0.5 + d)), put("P_non_returner", later * 0.5)
    return data


def test_the_verdicts():
    def run(**kwargs):
        data = _data(**kwargs)
        return mothers.verdict(data, mothers.resampled_sums(data, 400))

    passed = run(f=1.1, d=0.25)
    assert passed["verdict"] == "passed" and passed["A0"] and passed["A1"] and passed["A2"] and passed["A3"]
    assert passed["F"]["value"] == pytest.approx(1.1, abs=0.01) and passed["D"]["value"] == pytest.approx(0.25)
    more = run(f=1.0, d=0.25)
    assert more["verdict"] == "not passed" and more["A1"] and not more["A2"] and "not established" in more["reading"]
    small = run(f=1.015, d=0.25, noise=False)  # above 1 in every resample, below the bar
    assert small["F"]["interval"][0] > 1 and not small["A2"] and small["verdict"] == "not passed"
    no_lead = run(f=1.1, d=0.25, r=1.1)
    assert no_lead["verdict"] == "not passed" and not no_lead["A3"] and "reading" not in no_lead
    no_mechanism = run(f=1.1, d=0.0)
    assert no_mechanism["verdict"] == "not passed" and not no_mechanism["A1"]
    few = run(f=1.1, d=0.25, later=1)  # 600 later conceptions per kind: below A0's floor
    assert not few["A0"] and few["verdict"] == "not answered"
    rare = _data(f=1.1, d=0.25)
    rare[:, mothers.COLUMNS.index("C_non_returner")] = 0
    rare[0, mothers.COLUMNS.index("C_non_returner")] = 5000
    out = mothers.verdict(rare, mothers.resampled_sums(rare, 400))
    assert out["A0"] and out["A2"] is None and out["verdict"] == "not answered"


def test_resamples_draw_whole_episodes():
    data = _data(f=1.1, d=0.25)
    boot = mothers.resampled_sums(data, 300)
    assert boot.shape == (300, len(mothers.COLUMNS)) and (boot == mothers.resampled_sums(data, 300)).all()
    # Every resample holds as many episodes as the data: constant columns keep their sum.
    assert (mothers.col(boot, "M_returner") == 4 * len(data)).all()
    assert mothers.col(boot, "C_returner").std() > 0


def test_the_futility_measure_and_the_two_parts():
    row = _row()
    assert mothers.changed_share([row]) == 0.0
    row["conceptions"][0][5] = "m2"  # the nearest was another male than the father
    assert mothers.changed_share([row]) == pytest.approx(1 / 5)
    row["conceptions"][5][5] = "m2"  # a non-returner's conception does not count
    assert mothers.changed_share([row]) == pytest.approx(1 / 5)
    assert mothers.changed_share([]) is None
    parts = list(mothers.PARTS.values())
    assert parts[0] + parts[1] == mothers.SEEDS == list(range(30000, 36000)) and len(parts[0]) == 1000


def test_no_verdict_on_the_full_sample_without_the_go_ahead_of_the_futility_check(tmp_path, monkeypatch):
    monkeypatch.setattr(mothers, "RESULTS", tmp_path)
    data = _data(f=1.1, d=0.25, episodes=6000)
    table = {"seeds": [30000, 35999], "columns": mothers.COLUMNS, "rows": data.astype(int).tolist()}
    (tmp_path / "pair_bonding_mothers_table.json").write_text(json.dumps(table))
    monkeypatch.setattr(mothers, "RESAMPLES", 50)
    monkeypatch.setattr(mothers.resampled_sums, "__defaults__", (50, 0))

    def verdict():
        mothers.main()
        return json.loads((tmp_path / "pair_bonding_mothers_screen.json").read_text())["verdict"]

    assert verdict().startswith("not answered")
    check = {"kill": True, "bar": mothers.MIN_CHANGED_SHARE}
    (tmp_path / "pair_bonding_mothers_interim.json").write_text(json.dumps(check))
    assert verdict() == "stopped by the futility rule"
    (tmp_path / "pair_bonding_mothers_interim.json").write_text(json.dumps(dict(check, kill=False)))
    assert verdict() == "passed"


def test_the_rule_named_him_is_recorded_only_when_it_did():
    env = base_world(choice="nearest")
    f0, m1 = env.predators[:2]
    f0.last_giver = m1.id  # also the nearest
    f0.energy = 13.0
    stop(env)
    assert env.conception_log[0][2] == m1.id and env.conception_log[0][4] is False
    env = world()
    f0, m1 = env.predators[:2]
    f0.kind = "non_returner"
    f0.last_giver = m1.id
    f0.energy = 13.0
    stop(env)
    assert env.conception_log[0][2] == m1.id and env.conception_log[0][4] is False
